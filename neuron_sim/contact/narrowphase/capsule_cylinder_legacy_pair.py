# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: pair-local MPR tiles.
"""Pair-local capsule-cylinder MPR with four optional perturbation queries."""

from math import cos, hypot, sin

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.narrowphase import capsule_cylinder_perturb_pose as perturb
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.linesearch.solver_linesearch import kernel as expr
from neuron_sim.contact.narrowphase.legacy_cylinder_side_contacts import _Geometry
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame
from neuron_sim.types import Binding, DisableBit, GeomType

OPERATOR = Operator(
    name="capsule_cylinder_legacy_pair",
    summary="Pair-local capsule-cylinder MPR contacts with four optional perturbation queries.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_capsule_cylinder_legacy_pair', ('geom_xpos', 'geom_xmat'),
                  ('valid', 'cand_dist', 'cand_pos', 'cand_frame'))


_EPS = 2.**-52


def _radial_length(work, square):
    """Restoring square root: consume 24 significand bits and one rounding bit.

    Make the exponent even before extracting digits. The trial subtraction
    tests (root + bit)**2 against the radicand using only the remainder.
    A normal binary32 input cannot be the square of a midpoint.
    """
    cx = work.cx
    rows = square.tile.shape[0]

    def integer(op, left, right):
        dest = work.own(cx.temp(rows, 1, nl.int32))
        operand = right.tile.ref() if isinstance(right, expr._Tile) else right
        cx.ops.append((op, dest.tile.ref(), left.tile.ref(), operand))
        cx.instructions['Vector' if op in ('and', 'shift') else 'GpSimd'] += 1
        return dest

    exponent = integer('shift', square, 23)
    biased = integer('plus', exponent, 127)
    odd = integer('and', biased, 1)
    mantissa = integer('plus', integer('and', square, 0x7fffff), 1 << 23)
    scaled = integer('plus', mantissa, integer('times', mantissa, odd))
    remainder = integer('times', scaled, 2)
    root = integer('and', scaled, 0)
    bit = integer('plus', root, 1 << 24)

    def digit():
        trial = integer('plus', integer('times', root, 2), bit)
        take = integer('at_least', remainder, trial)
        rest = integer('minus', remainder, integer('times', take, trial))
        work.assign(remainder, integer('times', rest, 2))
        work.assign(root, integer('plus', root, integer('times', take, bit)))
        work.assign(bit, integer('shift', bit, 1))

    work.loop(25, digit)
    rounded = integer('shift', integer('plus', root, 1), 1)
    base = integer('times', integer('shift', integer('plus', biased, -2), 1), 1 << 23)
    bits = integer('plus', base, rounded)
    result = work.temp(rows, 1)
    cx.ops.append(('as_float', result.tile.ref(), bits.tile.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _radial_unit(work, radial, square):
    """Divide by the rounded length without first rounding its reciprocal.

    Scale by powers of two to put the initial ratio in [1, 2) for nonzero
    components. Each restoring step subtracts at most once; the remainder
    stays exact in float32. A quotient of two significands cannot tie.
    """
    mark = len(work.temps)
    minimum = 2.**-126
    length = _radial_length(work, square.op('lt', minimum).where(square.op('fill', minimum), square))
    usable = (-length).op('lt', -1e-15)
    magnitude = abs(radial)
    scale = magnitude.op('mask_bits', 0x7f800000)
    denominator_scale = length.op('mask_bits', 0x7f800000).op('recip_exact')
    divisor = length * denominator_scale
    numerator = magnitude * scale.op('le', 0.).where(scale.op('fill', 1.), scale).op('recip_exact')
    small = divisor > numerator
    remainder = small.where(numerator * 2., numerator)
    quotient = numerator.op('fill', 0.)

    def digit():
        take = (divisor > remainder).op('le', 0.)
        work.assign(remainder, (remainder - take * divisor) * 2.)
        work.assign(quotient, quotient * 2. + take)

    work.loop(24, digit)
    rounded = quotient + (remainder > divisor)
    factor = scale * denominator_scale
    factor = small.where(factor * .5, factor)
    unit = (rounded * 2.**-23) * factor
    result = usable.where(radial.op('lt', 0.).where(-unit, unit), 0.)
    work.trim(mark, (result,))
    return result


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'mpr_loop':
            _repeat(slots, left, dest)
        elif op in ('and', 'shift'):
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left).view(nl.int32),
                               op0=nl.bitwise_and if op == 'and' else nl.right_shift, operand0=right,
                               engine=nisa.vector_engine)
        elif op in ('plus', 'times', 'minus', 'at_least'):
            func = nl.add if op == 'plus' else nl.multiply if op == 'times' else (
                nl.subtract if op == 'minus' else nl.greater_equal)
            dst, src = _conv._view(slots, dest), _conv._view(slots, left)
            if isinstance(right, int):
                nisa.tensor_scalar(dst=dst[:, :, :, 0], data=src[:, :, :, 0], op0=func, operand0=right,
                                   engine=nisa.gpsimd_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=func,
                                   engine=nisa.gpsimd_engine)
        elif op == 'as_float':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).view(nl.float32))
        else:
            expr.execute_ops(slots, ((op, dest, left, right),))


def _repeat(slots, ops, count):
    def body(index):
        execute_ops(slots, ops)
    nl.fori_loop(0, count, body, unroll=False)


def _direction(work, vec):
    square = work.dot(vec, vec)
    safe = square.op('le', 0.).where(square.op('fill', 1.), square)
    return vec * safe.op('rsqrt_exact')


def _portal_point(work, center, portal):
    origin, first, second, third = (entry[0] for entry in (center, *portal))
    dot, cross = work.dot, work.cross
    edge, side = second - first, third - first
    face = _direction(work, cross(edge, side))
    weights = (dot(cross(first, second), third), dot(cross(third, second), origin),
               dot(cross(origin, first), third), dot(cross(second, first), origin))
    flat = sum(weights[1:], weights[0]).op('le', _EPS)
    projected = (flat.op('fill', 0.), dot(cross(second, third), face), dot(cross(third, first), face),
                 dot(cross(first, second), face))
    weights = [flat.where(alt, weight) for alt, weight in zip(projected, weights, strict=True)]
    total = sum(weights[1:], weights[0])
    inv = total.op('le', 0.).where(total.op('fill', 1.), total).op('recip_exact')
    endpoints = []
    for geom in (1, 2):
        terms = [entry[geom] * weight for entry, weight in zip((center, *portal), weights, strict=True)]
        endpoints.append(sum(terms[1:], terms[0]) * inv)
    point = (endpoints[0] + endpoints[1]) * .5

    square, other, mixed = dot(edge, edge), dot(side, side), dot(edge, side)
    along, across = dot(first, edge), dot(first, side)
    det = square * other - mixed * mixed
    usable = abs(det).op('ge', _EPS) * (-other).op('lt', 0.)
    coeff = (across * mixed - other * along) * usable.where(det, 1.).inv()
    coeff2 = (-coeff * mixed - across) * usable.where(other, 1.).inv()
    inside = usable * coeff.op('ge', -_EPS) * coeff2.op('ge', -_EPS) * (coeff + coeff2).op('le', 1.)
    closest = first
    for start, end in ((first, second), (first, third), (second, third)):
        delta = end - start
        length2 = dot(delta, delta)
        frac = -dot(start, delta) * length2.op('le', 0.).where(length2.op('fill', 1.), length2).inv()
        candidate = frac.op('le', 0.).where(start, frac.op('ge', 1.).where(end, start + delta * frac))
        closest = (dot(closest, closest) > dot(candidate, candidate)).where(candidate, closest)
    return inside.where(first + edge * coeff + side * coeff2, closest), point


def _query(work, poses, sizes, tolerance, iterations, margin):
    """Discover and refine one MPR portal per row, freezing completed lanes."""
    mark = len(work.temps)
    pos1, mat1, pos2, mat2 = poses
    dot, cross = work.dot, work.cross
    origin = pos1 - pos2

    zero = origin.col(0).op('fill', 0.)
    at_zero = [abs(origin.col(index)).op('lt', _EPS) for index in range(3)]
    coincident = at_zero[0] * at_zero[1] * at_zero[2]
    origin = coincident.where(origin + work.pack((zero + 10 * _EPS, zero, zero)), origin)

    def support(unit):
        local = work.matrix(mat1, unit, True)
        pole = local.col(2)
        axial = ((-pole).op('lt', 0.) - pole.op('lt', 0.)) * sizes[0][1]
        ball = local * sizes[0][0]
        ball = work.pack((ball.col(0), ball.col(1), ball.col(2) + axial))
        left = pos1 + work.matrix(mat1, ball + local * (.5 * margin) if margin else ball)
        local = work.matrix(mat2, -unit, True)
        pole = local.col(2)
        radial = expr._Tile(work, local.tile.cols(0, 2))
        square = radial.col(0) * radial.col(0) + radial.col(1) * radial.col(1)
        radial = _radial_unit(work, radial, square) * sizes[1][0]
        axial = ((-pole).op('lt', 0.) - pole.op('lt', 0.)) * sizes[1][1]
        rim = work.pack((radial.col(0), radial.col(1), axial))
        right = pos2 + work.matrix(mat2, rim + local * (.5 * margin) if margin else rim)
        return left - right, left, right

    def choose(mask, new, old):
        return tuple(mask.where(a, b) for a, b in zip(new, old, strict=True))

    def update(dest, mask, new):
        for slot, value in zip(dest, new, strict=True):
            work.assign(slot, mask.where(value, slot))

    unit = _direction(work, -origin)
    initial = first = support(unit)
    direction = cross(origin, first[0])
    possible = (-dot(first[0], unit)).op('lt', -_EPS)
    segment = possible * dot(direction, direction).op('lt', _EPS)
    unit = _direction(work, direction)
    second = support(unit)
    active = possible * segment.op('le', 0.) * (-dot(second[0], unit)).op('lt', -_EPS)
    direction = cross(first[0] - origin, second[0] - origin)
    swap = dot(direction, origin).op('le', 0.)
    first, second = choose(swap, first, second), choose(swap, second, first)
    third = tuple(value.op('copy') for value in first)
    ready = active.op('fill', 0.)

    def discover():
        direction = cross(first[0] - origin, second[0] - origin)
        unit = _direction(work, direction)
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
        left, middle, right = first[0], second[0], third[0]
        face = _direction(work, cross(middle - left, right - left))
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

    work.loop(max(iterations, 35) + iterations + 4, refine)
    witness, point = _portal_point(work, (origin, pos1, pos2), (first, second, third))
    _, depth = work.norm(segment.where(initial[0], witness))
    result = ((segment + hit) * (-depth).op('lt', -_EPS), -depth + margin,
              segment.where((initial[1] + initial[2]) * .5, point))
    work.trim(mark, result)
    return result


def _legacy_unit(work, vector):
    square = work.dot(vector, vector)
    tiny = square.op('lt', 1e-30)
    zero = square.op('fill', 0.)
    fallback = work.pack((zero + 1., zero, zero))
    return tiny.where(fallback, vector * tiny.where(zero + 1., square).op('rsqrt_exact'))


def _trials(work, poses, pivot, normal):
    """Keep the double cross and quaternion diagonal order of legacy multiCCD."""
    primary = _legacy_unit(work, normal)
    use_y = abs(primary.col(1)).op('lt', .5)
    seed = work.pack((use_y.op('fill', 0.), use_y, use_y.op('le', 0.)))
    tangent = _legacy_unit(work, work.cross(work.cross(primary, seed), primary))
    half_angle = float(np.float32(.001)) * .5
    quat = work.temp(4, 4)
    cx = work.cx
    cx.issue('fill', quat.tile.cols(0), quat.tile.cols(0), cos(half_angle))
    for index, axis in enumerate((tangent, work.cross(primary, tangent))):
        for offset, sign in enumerate((-1, 1)):
            cx.issue('scale', quat.tile.rows(2 * index + offset, 1).cols(1, 3), axis.tile, sign * sin(half_angle))
    rotation = work.own(_math.emit_quat_to_mat(cx, quat.tile))
    squares = quat * quat
    scalar, xx, yy, zz = (squares.col(index) for index in range(4))
    work.assign(rotation.col(0), (scalar - yy) + (xx - zz))
    work.assign(rotation.col(4), (scalar + yy) - (xx + zz))
    work.assign(rotation.col(8), (scalar - yy) - (xx - zz))
    inverse = work.own(_math.emit_mat_t(cx, rotation.tile))
    return tuple(work.own(tile) for pos, mat, rot in zip(poses[::2], poses[1::2], (rotation, inverse), strict=True)
                 for tile in perturb._rotate(cx, pos.tile, mat.tile, pivot.tile, rot.tile))


def _fixed(work, point, poses, sizes):
    cap, capmat, cyl, cylmat = poses
    rows = point.tile.shape[0]
    capmat, cylmat = capmat.expand(rows, 9), cylmat.expand(rows, 9)
    local = work.matrix(capmat, point - cap, True)
    pole = local.col(2)
    half = sizes[0][1]
    trimmed = pole.op('lt', -half).where(pole + half, (-pole).op('lt', -half).where(pole + -half, 0.))
    capnormal = work.matrix(capmat, _legacy_unit(work, work.pack((local.col(0), local.col(1), trimmed))))
    local = work.matrix(cylmat, point - cyl, True)
    height = abs(local.col(2))
    radial = work.pack((local.col(0), local.col(1), height.op('fill', 0.)))
    square = work.dot(radial, radial)
    length = square * square.op('le', 0.).where(square.op('fill', 1.), square).op('rsqrt_exact')
    radius, half = sizes[1]
    side = height.op('le', .95 * half) * (abs(height + -half) - abs(length + -radius) * .25).op('ge', 0.)
    return side.where(_legacy_unit(work, capnormal - work.matrix(cylmat, _legacy_unit(work, radial))), capnormal)


def emit(cx, xpos, xmat, sizes, tolerance, iterations, *, margin=0., multiccd=True):
    """Borrow one legacy pair's poses and return valid, distance, position and frame for five trial slots."""
    if xpos.shape != (2, 3) or xmat.shape != (2, 9):
        raise ValueError('expected two centers and two row-major rotation matrices')
    work = _Geometry(cx)

    def wrap(tile):
        return expr._Tile(work, tile)

    first, second = wrap(xpos.rows(0, 1)), wrap(xpos.rows(1, 1))
    matrices = tuple(wrap(xmat.rows(index, 1)) for index in range(2))
    poses = (first, matrices[0], second, matrices[1])
    base, dist, pivot = _query(work, poses, sizes, tolerance, iterations, margin)
    normal = _fixed(work, pivot, poses, sizes)
    main_frame = work.own(_frame(cx, normal.tile))
    if multiccd:
        queries = _trials(work, poses, pivot, normal)
        hit, _, point = _query(work, queries, sizes, tolerance, iterations, margin)
        trial = _fixed(work, point, poses, sizes)
    threshold2 = (1e-3 * min(sum(sizes[0]), hypot(*sizes[1])))**2
    records = tuple(cx.temp(5, width, kind) for width, kind in ((1, nl.int32), (1, nl.float32),
                                                                (3, nl.float32), (9, nl.float32)))
    kept = []
    for index in range(5):
        if index and not multiccd:
            for dest in records:
                cx.issue('fill', dest.rows(index, 1), dest.rows(index, 1), 0.)
            continue
        valid = base if not index else base * hit.part(index - 1, 1)
        world = pivot if not index else point.part(index - 1, 1)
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


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def make():
        if sorted(m.geom_type) != [GeomType.CAPSULE, GeomType.CYLINDER] or not m.opt.disableflags & DisableBit.NATIVECCD:
            raise ValueError('expected one legacy capsule-cylinder pair')
        margin = float(m.pair_margin[0] if m.npair else sum(m.geom_margin))
        order = tuple(sorted(range(2), key=lambda index: m.geom_type[index]))
        sizes = tuple(tuple(map(float, m.geom_size[index][:2])) for index in order)
        cx = _conv.Context(G)
        inputs = (cx.temp(2, 3), cx.temp(2, 9))
        poses = tuple(_conv.gather_static(cx, tile, order) for tile in inputs)
        records = emit(cx, *poses, sizes, float(m.opt.ccd_tolerance), m.opt.ccd_iterations, margin=margin,
                       multiccd=not m.opt.disableflags & DisableBit.MULTICCD)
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
