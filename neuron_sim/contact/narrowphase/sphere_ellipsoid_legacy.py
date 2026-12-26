# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched pair query.
"""Single-slot sphere–ellipsoid MPR, independent of the global candidate layout."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.narrowphase import ellipsoid_pair_contact_frame as contact_frame
from neuron_sim.solver.linesearch.solver_linesearch import kernel as expr
from neuron_sim.contact.narrowphase.legacy_cylinder_side_contacts import _Geometry, execute_ops
from neuron_sim.primitives.prim_rsqrt import _MIN_NONTINY_SUM
from neuron_sim.types import Binding, DisableBit, GeomType

OPERATOR = Operator(
    name="sphere_ellipsoid_legacy",
    summary="Single-slot sphere-ellipsoid MPR contact, independent of the global candidate layout.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_sphere_ellipsoid_legacy', ('geom_xpos', 'geom_xmat'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))
_EPS = 2.**-52


def _inverse(value):
    return abs(value).op('le', 0.).where(value.op('fill', 1.), value).inv()


def _initial_unit(work, vector):
    """Avoid table rounding before the initial MPR collinearity test."""
    square = work.dot(vector, vector)
    tiny = square.op('lt', _MIN_NONTINY_SUM)
    safe = square.op('le', 0.).where(square.op('fill', 1.), square)
    inverse = safe.op('rsqrt_exact')
    length = square * inverse
    zero = length.op('fill', 0.)
    unit = tiny.where(work.pack((zero + 1., zero, zero)), vector * inverse)
    nonzero = (-abs(vector)).op('lt', 0.)
    axial = (nonzero.col(0) + nonzero.col(1) + nonzero.col(2)).op('le', 1.) * length.op('ge', 1e-15)
    signed = (-vector).op('lt', 0.) - vector.op('lt', 0.)
    return axial.where(signed, unit), length


def _witness(work, first, second, third):
    dot = work.dot
    edge, side = second - first, third - first
    square, other, mixed = dot(edge, edge), dot(side, side), dot(edge, side)
    along, across = dot(first, edge), dot(first, side)
    det = square * other - mixed * mixed
    usable = abs(det).op('ge', _EPS) * (-other).op('lt', 0.)
    coeff = (across * mixed - other * along) * usable.where(det, 1.).inv()
    coeff2 = (-coeff * mixed - across) * usable.where(other, 1.).inv()
    inside = usable * coeff.op('ge', -_EPS) * coeff2.op('ge', -_EPS) * (coeff + coeff2).op('le', 1.)
    closest = None
    for start, end in ((first, second), (first, third), (second, third)):
        delta = end - start
        length2 = dot(delta, delta)
        frac = -dot(start, delta) * length2.op('le', 0.).where(length2.op('fill', 1.), length2).inv()
        candidate = frac.op('le', 0.).where(start, frac.op('ge', 1.).where(end, start + delta * frac))
        if closest is None:
            closest = candidate
        else:
            closest = (dot(closest, closest) > dot(candidate, candidate)).where(candidate, closest)
    return inside.where(first + edge * coeff + side * coeff2, closest)


def _query(work, poses, radius, axes, tolerance, iterations, margin):
    """Keep (Minkowski point, midpoint, direction, unit local support, length) per vertex."""
    mark = len(work.temps)
    pos1, mat1, pos2, mat2 = poses
    dot, cross = work.dot, work.cross
    origin = pos1 - pos2

    zero = origin.col(0).op('fill', 0.)
    at_zero = [abs(origin.col(index)).op('lt', _EPS) for index in range(3)]
    coincident = at_zero[0] * at_zero[1] * at_zero[2]
    origin = coincident.where(origin + work.pack((zero + 10 * _EPS, zero, zero)), origin)

    def support(unit, initial=False):
        local = work.matrix(mat1, unit, True)
        left = work.matrix(mat1, local * radius + local * (.5 * margin))
        local = work.matrix(mat2, unit, True)
        pole, length = _initial_unit(work, local * axes) if initial else work.norm(local * axes)
        right = work.matrix(mat2, pole * axes + local * (.5 * margin))
        point = (pos1 + left) - (pos2 - right) if initial else origin + (left + right)
        return point, ((pos1 + left) + (pos2 - right)) * .5, unit, pole, length

    def chord(start, end):
        delta = end[2] - start[2]
        change = end[3] - start[3]
        local = work.matrix(mat2, delta, True)
        ball = work.matrix(mat1, work.matrix(mat1, delta, True) * (radius + .5 * margin))
        edge = ball + work.matrix(mat2, axes * change + local * (.5 * margin))
        height = (dot(delta, delta) * (radius + margin) + start[4] * dot(change, change)) * -.5
        return edge, height

    def choose(mask, new, old):
        return tuple(mask.where(a, b) for a, b in zip(new, old, strict=True))

    def update(dest, mask, new):
        for slot, value in zip(dest, new, strict=True):
            work.assign(slot, mask.where(value, slot))

    unit = _initial_unit(work, -origin)[0]
    initial = first = support(unit, initial=True)
    direction = cross(origin, first[0])
    possible = (-dot(first[0], unit)).op('lt', -_EPS)
    segment = possible * dot(direction, direction).op('lt', _EPS)
    unit = work.norm(direction)[0]
    second = support(unit)
    active = possible * segment.op('le', 0.) * (-dot(second[0], unit)).op('lt', -_EPS)
    direction = cross(first[0] - origin, second[0] - origin)
    swap = dot(direction, origin).op('le', 0.)
    first, second = choose(swap, first, second), choose(swap, second, first)
    third = tuple(value.op('copy') for value in first)
    ready = active.op('fill', 0.)

    def discover():
        direction = cross(first[0] - origin, second[0] - origin)
        unit = work.norm(direction)[0]
        new = support(unit)
        live = active * (-dot(new[0], unit)).op('lt', -_EPS)
        replace2 = live * dot(cross(first[0], new[0]), origin).op('lt', -_EPS)
        replace1 = live * replace2.op('le', 0.) * dot(cross(new[0], second[0]), origin).op('lt', -_EPS)
        found = live - replace1 - replace2
        update(third, found, new)
        update(first, replace1, new)
        update(second, replace2, new)
        work.assign(ready, ready + found)
        work.assign(active, replace1 + replace2)

    work.loop(max(iterations, 35), discover)
    work.assign(active, ready)
    enclosed = ready.op('fill', 0.)
    steps = ready.op('fill', 0.)
    hit = ready.op('fill', 0.)

    def refine():
        edge, height12 = chord(first, second)
        side, height13 = chord(first, third)
        axis = first[2]
        axial = dot(axis, cross(edge, side))
        face = work.norm(axis * axial + cross(axis, side) * height12 - cross(axis, edge) * height13)[0]
        work.assign(enclosed, (enclosed + dot(face, first[0]).op('ge', -_EPS)).op('ge', 1.))
        new = support(face)
        offsets = [chord(new, vertex) for vertex in (first, second, third)]
        stop = steps.op('ge', iterations + 1)
        for _, height in offsets:
            stop = stop + height.op('ge', -tolerance)
        stop = stop.op('ge', 1.)
        work.assign(hit, hit + active * enclosed * stop)
        live = active * stop.op('le', 0.) * (enclosed + dot(new[0], face).op('ge', -_EPS)).op('ge', 1.)
        divider = cross(new[0], origin)
        left, middle, right = (dot(offset, divider) for offset, _ in offsets)
        positive = (-left).op('lt', 0.)
        replace1 = live * (positive * (-middle).op('lt', 0.) + left.op('le', 0.) * right.op('le', 0.))
        replace2 = live * left.op('le', 0.) * replace1.op('le', 0.)
        update(third, live - replace1 - replace2, new)
        update(first, replace1, new)
        update(second, replace2, new)
        work.assign(steps, steps + enclosed)
        work.assign(active, live)

    work.loop(max(iterations, 35) + iterations + 4, refine)
    edge, height12 = chord(first, second)
    side, height13 = chord(first, third)
    area = cross(edge, side)
    left, mid, axis = first[:3]
    face = work.norm(axis * dot(axis, area) + cross(axis, side) * height12 - cross(axis, edge) * height13)[0]
    volume = dot(area, left - origin)
    flat = volume.op('le', _EPS)
    inverse = _inverse(flat.where(dot(area, face), volume))
    radial = cross(origin, left)
    center_weight = (-volume).op('lt', -_EPS) * dot(area, left) * inverse
    second_weight = flat.where(dot(cross(side, left), face), dot(radial, side)) * inverse
    third_weight = flat.where(dot(cross(left, edge), face), -dot(radial, edge)) * inverse
    point = (mid + ((pos1 + pos2) * .5 - mid) * center_weight + (second[1] - mid) * second_weight
             + (third[1] - mid) * third_weight)
    witness = _witness(work, left, second[0], third[0])
    normal, depth = work.norm(segment.where(initial[0], witness))
    result = ((segment + hit) * (-depth).op('lt', -_EPS), -depth + margin, segment.where(initial[1], point), normal)
    work.trim(mark, result)
    return result


def _fixed(work, poses, axes, point, direction):
    pos1, mat1, pos2, mat2 = poses
    sphere = work.matrix(mat1, work.norm(work.matrix(mat1, point - pos1, True))[0])
    local = work.matrix(mat2, point - pos2, True)
    normal = work.norm(work.matrix(mat2, -direction, True))[0]
    square = axes * axes
    inverse = square.inv()
    scaled = work.dot(local * local, inverse) + -1.
    inside = scaled.op('le', 0.)
    active = inside.op('copy')
    processed = inside.op('le', 0.)

    def project():
        coeff = work.dot(normal * normal, inverse)
        linear = work.dot(local * normal, inverse)
        det = linear * linear - coeff * scaled
        step = (det.op('ge', 0.).where(det, 0.).sqrt() - linear) * _inverse(coeff)
        live = active * det.op('ge', 1e-15) * coeff.op('ge', 1e-15) * step.op('ge', 0.)
        updated = work.norm((local + normal * step) * inverse)[0]
        change = updated - normal
        work.assign(active, live * work.dot(change, change).op('ge', 1e-12))
        work.assign(processed, (processed + live).op('ge', 1.))
        work.assign(normal, live.where(updated, normal))

    work.loop(30, project)
    weighted = local * local * square
    lagrange = scaled.op('fill', 0.)

    def solve():
        reciprocal = (square + lagrange).inv()
        term = weighted * reciprocal * reciprocal
        value = term.col(0) + term.col(1) + term.col(2) + -1.
        slope = work.dot(term, reciprocal) * 2.
        step = value * _inverse(slope)
        live = inside.op('le', 0.) * value.op('ge', 1e-6) * slope.op('ge', 1e-15) * step.op('ge', 1e-6)
        work.assign(lagrange, lagrange + live.where(step, 0.))

    work.loop(30, solve)
    outside = work.norm(local * (square + lagrange).inv())[0]
    ellipsoid = work.matrix(mat2, work.norm(inside.where(normal, outside))[0])
    return processed.where(work.norm(sphere - ellipsoid)[0], sphere)


def emit(cx, xpos, xmat, sizes, tolerance, iterations, *, margin=0.):
    """Borrow sphere-first poses and return four owned one-row record tiles."""
    if xpos.shape != (2, 3) or xmat.shape != (2, 9):
        raise ValueError('expected two centers and two row-major rotation matrices')
    work = _Geometry(cx)
    poses = tuple(expr._Tile(work, field.rows(index, 1)) for index in range(2) for field in (xpos, xmat))
    axes = work.pack([poses[0].col(0).op('fill', size) for size in sizes[1]])
    valid, dist, point, direction = _query(work, poses, sizes[0][0], axes, tolerance, iterations, margin)
    normal = _fixed(work, poses, axes, point, direction)
    frame = work.own(contact_frame.emit(cx, normal.tile))
    mask = cx.temp(1, 1, nl.int32)
    cx.issue('copy', mask, valid.tile)
    values = tuple(valid.where(value, 0.) for value in (dist, point, frame))
    work.trim(0, values)
    return (mask, *(value.tile for value in values))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def make():
        if (sorted(m.geom_type) != [GeomType.SPHERE, GeomType.ELLIPSOID]
                or not m.opt.disableflags & DisableBit.NATIVECCD):
            raise ValueError('expected one legacy sphere-ellipsoid pair')
        margin = float(m.pair_margin[0] if m.npair else sum(m.geom_margin))
        order = tuple(sorted(range(2), key=lambda index: m.geom_type[index]))
        sizes = tuple(tuple(map(float, m.geom_size[index])) for index in order)
        cx = _conv.Context(G)
        inputs = (cx.temp(2, 3), cx.temp(2, 9))
        poses = tuple(_conv.gather_static(cx, tile, order) for tile in inputs)
        records = emit(cx, *poses, sizes, float(m.opt.ccd_tolerance), m.opt.ccd_iterations, margin=margin)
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

        cx.instructions['DMA'] += 2 + len(outputs)
        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:2])
    return m.cache((__name__, G), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
