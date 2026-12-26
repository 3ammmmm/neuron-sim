# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched cylinder pairs.
"""NKI port of the non-native multiCCD trials of cylinder-cylinder contacts."""

from math import cos, hypot, sin

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.narrowphase import capsule_cylinder_perturb_pose as perturb
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.linesearch.solver_linesearch import kernel as expr
from neuron_sim.contact.narrowphase.legacy_cylinder_side_contacts import _fixed, _Geometry, _rim, _witness, execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.types import Binding, DisableBit, GeomType

OPERATOR = Operator(
    name="legacy_cylinder_pair",
    summary="Non-native MPR contacts of one cylinder pair with four multiCCD trial queries.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_legacy_cylinder_pair', ('geom_xpos', 'geom_xmat'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))


_EPS = 2.**-52


def _query(work, poses, sizes, tolerance, iterations, margin):
    """Discover and refine one MPR portal per row, freezing completed lanes."""
    mark = len(work.temps)
    pos1, mat1, pos2, mat2 = poses
    dot, cross = work.dot, work.cross
    origin = pos1 - pos2

    zero = origin.col(0).op('fill', 0.)
    at_zero = [abs(origin.col(index)).op('lt', _EPS) for index in range(3)]
    coincident = at_zero[0] * at_zero[1] * at_zero[2]
    origin = coincident.where(work.pack((zero + 10 * _EPS, zero, zero)), origin)

    def support(direction):
        unit, _ = work.norm(direction)
        left = _rim(work, pos1, mat1, sizes[0], unit)
        right = _rim(work, pos2, mat2, sizes[1], -unit)
        if margin:
            padding = unit * (.5 * margin)
            left, right = left + padding, right - padding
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
    result = ((segment + hit) * (-depth).op('lt', -_EPS), -depth + margin, segment.where(initial[1], point), normal)
    work.trim(mark, result)
    return result


def _trials(work, poses, pivot, frame):
    cx = work.cx
    quat = work.temp(4, 4)
    cx.issue('fill', quat.tile.cols(0), quat.tile.cols(0), cos(.0005))
    for row in range(4):
        tangent = frame.tile.cols(3 + 3 * (row // 2), 3)
        cx.issue('scale', quat.tile.rows(row, 1).cols(1, 3), tangent, (-1, 1)[row % 2] * sin(.0005))
    rotation = work.own(_math.emit_quat_to_mat(cx, quat.tile))
    inverse = work.own(_math.emit_mat_t(cx, rotation.tile))
    return tuple(work.own(tile) for pos, mat, rot in zip(poses[::2], poses[1::2], (rotation, inverse), strict=True)
                 for tile in perturb._rotate(cx, pos.tile, mat.tile, pivot.tile, rot.tile))


def emit(cx, xpos, xmat, sizes, tolerance, iterations, *, margin=0., multiccd=True):
    """Borrow one legacy pair's poses and return valid, distance, position and frame for five trial slots."""
    if xpos.shape != (2, 3) or xmat.shape != (2, 9):
        raise ValueError('expected two centers and two row-major rotation matrices')
    work = _Geometry(cx)

    def wrap(tile):
        return expr._Tile(work, tile)

    first, second = wrap(xpos.rows(0, 1)), wrap(xpos.rows(1, 1))
    matrices = tuple(wrap(xmat.rows(index, 1)) for index in range(2))
    if multiccd:
        offset = second - first
        axes = [work.pack(tuple(mat.col(index) for index in (2, 5, 8))) for mat in matrices]
        skew = work.cross(*axes)
        radial = work.norm(work.cross(axes[0], offset))[1] + -sum(size[0] for size in sizes)
        axial = abs(work.dot(axes[0], offset)) + -sum(size[1] for size in sizes)
        origin = (work.dot(skew, skew).op('le', 0.) * (radial > axial)).where(first, 0.)
    else:
        origin = first.op('fill', 0.)
    poses = (first - origin, matrices[0], second - origin, matrices[1])
    base, dist, pivot, normal = _query(work, poses, sizes, tolerance, iterations, margin)
    normal = _fixed(work, pivot, normal, poses, sizes)
    main_frame = work.own(_frame(cx, normal.tile))
    if multiccd:
        queries = _trials(work, poses, pivot, main_frame)
        hit, _, point, trial = _query(work, queries, sizes, tolerance, iterations, margin)
        trial = _fixed(work, point, trial, poses, sizes)
    threshold2 = (1e-3 * min(hypot(*size) for size in sizes))**2
    records = tuple(cx.temp(5, width, kind) for width, kind in ((1, nl.int32), (1, nl.float32),
                                                                (3, nl.float32), (9, nl.float32)))
    kept = []
    for index in range(5):
        if index and not multiccd:
            for dest in records:
                cx.issue('fill', dest.rows(index, 1), dest.rows(index, 1), 0.)
            continue
        valid = base if not index else base * hit.part(index - 1, 1)
        world = origin + (pivot if not index else point.part(index - 1, 1))
        for prior, accepted in kept:
            delta = world - prior
            valid = valid * (accepted * work.dot(delta, delta).op('le', threshold2)).op('le', 0.)
        frame = work.own(_frame(cx, trial.part(index - 1, 1).tile)) if index else main_frame
        kept.append((world, valid))
        for dest, value in zip(records, (valid, valid.where(dist, 0.), valid.where(world, 0.),
                                         valid.where(frame, 0.)), strict=True):
            cx.issue('copy', dest.rows(index, 1), value.tile)
    work.trim(0)
    return records


def _cut(cx, valid, capacity):
    """Pair-local consumer; all trials inherit the same distance, so keep the first K hits."""
    work = _Geometry(cx)
    result = cx.temp(1, 7, nl.int32)
    retained = work.own(cx.binary('fill', valid.rows(0, 1), 0.))
    dropped = retained
    for index in range(5):
        hit = work.own(cx.binary('copy', valid.rows(index, 1)))
        take = retained.op('lt', capacity) * hit
        cx.issue('copy', result.cols(2 + index), take.tile)
        retained, dropped = retained + take, dropped + (hit - take)
    cx.issue('copy', result.cols(0), retained.tile)
    cx.issue('copy', result.cols(1), dropped.tile)
    work.trim(0)
    return result


def build(m, G=1, *, capacities=()):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    if any(type(limit) is not int or limit < 0 for limit in capacities):
        raise ValueError('capacities must be nonnegative integers')

    def make():
        if tuple(m.geom_type) != (GeomType.CYLINDER,) * 2 or not m.opt.disableflags & DisableBit.NATIVECCD:
            raise ValueError('expected one legacy cylinder pair')
        margin = float(m.pair_margin[0] if m.npair else sum(m.geom_margin))
        sizes = tuple(tuple(map(float, size[:2])) for size in m.geom_size)
        cx = _conv.Context(G)
        inputs = (cx.temp(2, 3), cx.temp(2, 9))
        records = emit(cx, *inputs, sizes, float(m.opt.ccd_tolerance), m.opt.ccd_iterations, margin=margin,
                       multiccd=not m.opt.disableflags & DisableBit.MULTICCD)
        cuts = tuple(_cut(cx, records[0], limit) for limit in capacities)
        outputs = tuple(tile.slot for tile in (*records, *cuts))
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

        writes = BINDING.writes + tuple(f'cut_{limit}' for limit in capacities)
        cx.instructions['DMA'] += 2 + len(outputs)
        return _conv.Kernel(BINDING.segment, BINDING.reads, writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:2])
    return m.cache((__name__, G, tuple(capacities)), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
