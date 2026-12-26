# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched cylinder pairs.
"""Pair-local NKI port of the legacy parallel-cylinder side queries."""

from math import hypot

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.narrowphase import capsule_cylinder_perturb_pose as perturb
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.linesearch.solver_linesearch import kernel as expr
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding, DisableBit, GeomType

OPERATOR = Operator(
    name="legacy_cylinder_side_contacts",
    summary="Legacy side contacts of one zero-margin parallel cylinder pair in five trial slots.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_legacy_cylinder_side_contacts', ('geom_xpos', 'geom_xmat'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))
_EPS = 2.**-52


class _Geometry(expr._Arena):
    def dot(self, left, right):
        return self.own(_math.emit_dot3(self.cx, left.tile, right.tile))

    def cross(self, left, right):
        return self.own(_math.emit_cross(self.cx, left.tile, right.tile))

    def norm(self, vec):
        return tuple(self.own(tile) for tile in emit_normalize3(self.cx, vec.tile))

    def matrix(self, mat, vec, transpose=False):
        op = _math.emit_mat_t_vec if transpose else _math.emit_mat_vec
        return self.own(op(self.cx, mat.tile, vec.tile))

    def loop(self, count, body):
        start, mark = len(self.cx.ops), len(self.temps)
        body()
        self.trim(mark)
        ops = tuple(self.cx.ops[start:])
        self.cx.ops[start:] = [('mpr_loop', count, ops, None)]

    def assign(self, dest, value):
        self.cx.issue('copy', dest.tile, value.tile)


def _rim(work, center, mat, size, direction):
    local = work.matrix(mat, direction, True)
    axial = local.col(2)
    circle, length = work.norm(work.pack((local.col(0), local.col(1), axial.op('fill', 0.))))
    circle = length.op('le', 1e-15).where(circle.op('fill', 0.), circle * size[0])
    height = ((-axial).op('lt', 0.) - axial.op('lt', 0.)) * size[1]
    return center + work.matrix(mat, work.pack((circle.col(0), circle.col(1), height)))


def _witness(work, center, portal):
    """Interpolate the original supports' midpoint, not the closest point on the portal."""
    vertices = (center, *portal)
    origin, left, middle, right = (vertex[0] for vertex in vertices)
    cross, dot = work.cross, work.dot
    face, _ = work.norm(cross(middle - left, right - left))
    weights = [dot(cross(left, middle), right), dot(cross(right, middle), origin),
               dot(cross(origin, left), right), dot(cross(middle, left), origin)]
    flat = (origin.col(0).op('fill', 0.), dot(cross(middle, right), face),
            dot(cross(right, left), face), dot(cross(left, middle), face))
    fallback = sum(weights[1:], weights[0]).op('le', _EPS)
    weights = [fallback.where(other, weight) for weight, other in zip(weights, flat, strict=True)]
    total = sum(weights[1:], weights[0])
    inv = abs(total).op('le', 0.).where(total.op('fill', 1.), total).inv()
    terms = [vertex[1] * (weight * inv) for weight, vertex in zip(weights, vertices, strict=True)]
    closest = left
    projected = face * dot(left, face)
    inside = total.op('fill', 1.)
    for start, end in ((left, middle), (middle, right), (right, left)):
        edge = end - start
        inside = inside * dot(cross(edge, projected - start), face).op('ge', 0.)
        square = dot(edge, edge)
        frac = -dot(start, edge) * square.op('le', 0.).where(square.op('fill', 1.), square).inv()
        frac = frac.op('lt', 0.).where(frac.op('fill', 0.), frac)
        frac = frac.op('ge', 1.).where(frac.op('fill', 1.), frac)
        candidate = start + edge * frac
        closest = (dot(closest, closest) > dot(candidate, candidate)).where(candidate, closest)
    return inside.where(projected, closest), sum(terms[1:], terms[0])


def _query(work, poses, sizes, tolerance, iterations):
    """Discover and refine one MPR portal per row, freezing completed lanes."""
    mark = len(work.temps)
    pos1, mat1, pos2, mat2 = poses
    dot, cross = work.dot, work.cross
    origin = pos1 - pos2

    def support(direction):
        unit, _ = work.norm(direction)
        left = _rim(work, pos1, mat1, sizes[0], unit)
        right = _rim(work, pos2, mat2, sizes[1], -unit)
        return left - right, (left + right) * .5

    def choose(mask, new, old):
        return tuple(mask.where(a, b) for a, b in zip(new, old, strict=True))

    def update(dest, mask, new):
        for slot, value in zip(dest, new, strict=True):
            work.assign(slot, mask.where(value, slot))

    initial = first = support(-origin)
    direction = cross(origin, first[0])
    possible = (-dot(first[0], work.norm(-origin)[0])).op('lt', -_EPS)
    segment = possible * dot(direction, direction).op('lt', _EPS)
    second = support(direction)
    active = possible * segment.op('le', 0.) * (-dot(second[0], work.norm(direction)[0])).op('lt', -_EPS)
    direction = cross(first[0] - origin, second[0] - origin)
    swap = dot(direction, origin).op('le', 0.)
    first, second = choose(swap, first, second), choose(swap, second, first)
    third = tuple(value.op('copy') for value in first)
    ready = active.op('fill', 0.)

    def discover():
        direction = cross(first[0] - origin, second[0] - origin)
        new = support(direction)
        live = active * (-dot(new[0], work.norm(direction)[0])).op('lt', -_EPS)
        replace2 = live * dot(cross(first[0], new[0]), origin).op('lt', -_EPS)
        replace1 = live * replace2.op('le', 0.) * dot(cross(new[0], second[0]), origin).op('lt', -_EPS)
        found = live - replace1 - replace2
        update(third, found, new)
        update(first, replace1, new)
        update(second, replace2, new)
        work.assign(ready, ready + found)
        work.assign(active, replace1 + replace2)

    work.loop(max(iterations, 4), discover)
    work.assign(active, ready)
    enclosed = ready.op('fill', 0.)
    steps = ready.op('fill', 0.)
    hit = ready.op('fill', 0.)

    def refine():
        left, middle, right = first[0], second[0], third[0]
        face, _ = work.norm(cross(middle - left, right - left))
        work.assign(enclosed, (enclosed + dot(face, left).op('ge', -_EPS)).op('ge', 1.))
        new = support(face)
        height = dot(new[0], face)
        advances = [height - dot(vertex, face) for vertex in (left, middle, right)]
        stop = (sum([value.op('le', tolerance) for value in advances], steps.op('ge', iterations + 1))).op('ge', 1.)
        work.assign(hit, hit + active * enclosed * stop)
        live = active * stop.op('le', 0.) * (enclosed + height.op('ge', -_EPS)).op('ge', 1.)
        divider = cross(new[0], origin)
        side = (-dot(left, divider)).op('lt', 0.)
        replace1 = live * (side * (-dot(middle, divider)).op('lt', 0.) + side.op('le', 0.) *
                           dot(right, divider).op('le', 0.))
        replace2 = live * side.op('le', 0.) * replace1.op('le', 0.)
        update(third, live - replace1 - replace2, new)
        update(first, replace1, new)
        update(second, replace2, new)
        work.assign(steps, steps + enclosed)
        work.assign(active, live)

    work.loop(2 * iterations + 4, refine)
    witness, point = _witness(work, (origin, (pos1 + pos2) * .5), (first, second, third))
    normal, depth = work.norm(segment.where(initial[0], witness))
    result = ((segment + hit) * (-depth).op('lt', -_EPS), -depth, segment.where(initial[1], point), normal)
    work.trim(mark, result)
    return result


def _fixed(work, point, normal, poses, sizes):
    normals, masks = [], []
    for (pos, mat), (radius, half) in zip(zip(poses[::2], poses[1::2], strict=True), sizes, strict=True):
        rows = point.tile.shape[0]
        mat = mat.expand(rows, 9)
        local = work.matrix(mat, point - pos, True)
        flat = work.pack((local.col(0), local.col(1), local.col(2).op('fill', 0.)))
        unit, radial = work.norm(flat)
        axial = abs(local.col(2))
        masks.append(axial.op('le', .95 * half) * (abs(axial + -half) - abs(radial + -radius) * .25).op('ge', 0.))
        normals.append(work.matrix(mat, unit))
    both = work.norm(normals[0] - normals[1])[0]
    return masks[0].where(masks[1].where(both, normals[0]), masks[1].where(-normals[1], normal))


def emit(cx, xpos, xmat, sizes, tolerance, iterations):
    """Borrow a zero-margin side pair's two pose rows; return five uncompressed trial records."""
    if xpos.shape != (2, 3) or xmat.shape != (2, 9):
        raise ValueError('expected two centers and two row-major rotation matrices')
    work = _Geometry(cx)

    def wrap(tile):
        return expr._Tile(work, tile)

    origin = wrap(xpos.rows(0, 1))
    poses = (origin.op('fill', 0.), wrap(xmat.rows(0, 1)), wrap(xpos.rows(1, 1)) - origin, wrap(xmat.rows(1, 1)))
    base, dist, pivot, normal = _query(work, poses, sizes, tolerance, iterations)
    axes = [work.pack(tuple(mat.col(index) for index in (2, 5, 8))) for mat in poses[1::2]]
    skew = work.cross(*axes)
    radial = work.norm(work.cross(axes[0], poses[2]))[1] + -sum(size[0] for size in sizes)
    axial = abs(work.dot(axes[0], poses[2])) + -sum(size[1] for size in sizes)
    base = base * work.dot(skew, skew).op('le', 0.) * (radial > axial)
    normal = _fixed(work, pivot, normal, poses, sizes)
    queries = tuple(work.own(tile) for tile in perturb.emit(cx, *(item.tile for item in (*poses, pivot, normal))))
    hit, _, point, trial = _query(work, queries, sizes, tolerance, iterations)
    trial = _fixed(work, point, trial, poses, sizes)
    threshold2 = (1e-3 * min(hypot(*size) for size in sizes))**2
    records = tuple(cx.temp(5, width, kind) for width, kind in ((1, nl.int32), (1, nl.float32),
                                                                (3, nl.float32), (9, nl.float32)))
    kept = []
    for index in range(5):
        valid = base if not index else base * hit.part(index - 1, 1)
        world = origin + (pivot if not index else point.part(index - 1, 1))
        for prior, accepted in kept:
            delta = world - prior
            valid = valid * (accepted * work.dot(delta, delta).op('le', threshold2)).op('le', 0.)
        axis = normal if not index else trial.part(index - 1, 1)
        frame = work.own(_frame(cx, axis.tile))
        kept.append((world, valid))
        for dest, value in zip(records, (valid, valid.where(dist, 0.), valid.where(world, 0.),
                                         valid.where(frame, 0.)), strict=True):
            cx.issue('copy', dest.rows(index, 1), value.tile)
    work.trim(0)
    return records


def _repeat(slots, ops, count):
    def body(index):
        expr.execute_ops(slots, ops)
    nl.fori_loop(0, count, body, unroll=False)


def execute_ops(slots, ops):
    """Lower a fused context containing the emitter's static device loops."""
    for op in ops:
        if op[0] == 'mpr_loop':
            _repeat(slots, op[2], op[1])
        else:
            expr.execute_ops(slots, (op,))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def make():
        if (tuple(m.geom_type) != (GeomType.CYLINDER,) * 2 or not m.opt.disableflags & DisableBit.NATIVECCD
                or m.opt.disableflags & DisableBit.MULTICCD or any(m.geom_margin) or any(m.pair_margin)):
            raise ValueError('expected one zero-margin legacy multiCCD cylinder pair')
        sizes = tuple(tuple(map(float, size[:2])) for size in m.geom_size)
        cx = _conv.Context(G)
        inputs = (cx.temp(2, 3), cx.temp(2, 9))
        records = emit(cx, *inputs, sizes, float(m.opt.ccd_tolerance), m.opt.ccd_iterations)
        outputs = tuple(tile.slot for tile in records)
        shapes, kinds, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

        @nki.jit
        def kernel(geom_xpos, geom_xmat):
            slots = [nl.ndarray(shape, kinds[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
            nisa.dma_copy(dst=slots[0], src=geom_xpos)
            nisa.dma_copy(dst=slots[1], src=geom_xmat)
            execute_ops(slots, ops)
            results = []
            for index in outputs:
                out = nl.ndarray(shapes[index], kinds[index], buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=slots[index])
                results.append(out)
            return tuple(results)

        cx.instructions['DMA'] += 6
        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:2])
    return m.cache((__name__, G), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
