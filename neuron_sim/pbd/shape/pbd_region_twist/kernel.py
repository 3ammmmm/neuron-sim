"""Resident two-region polar fits, continuous twist and XPBD projection."""

from math import pi

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as vec
from neuron_sim.cable.supports.cable_rotary_support.kernel import _unwrap
from neuron_sim.pbd.shape.pbd_region_volume.kernel import _sum_rows
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('pbd_region_twist',
                  ('timestep', 'position', 'velocity', 'acceleration', 'mass', 'rest_position',
                   'fixed', 'valid', 'axis', 'lower', 'upper', 'compliance', 'previous_angle', 'history_valid'),
                  ('predicted_position', 'position', 'velocity', 'angle', 'history_valid', 'gradient',
                   'multiplier', 'no_response'))
_FLAGS = ('fixed', 'valid', 'history_valid', 'no_response')
_EPS = float(np.finfo(np.float32).eps)


def _scratch(function):
    """Recycle local whole slots, retaining only returned tiles and caller slots."""
    def emit_local(cx, *args):
        owned = set(range(len(cx.shapes))) - cx.free
        result = function(cx, *args)
        for tile in result if isinstance(result, tuple) else (result,):
            owned.add(tile.slot)
        for slot in sorted(set(range(len(cx.shapes))) - owned - cx.free):
            rows, width = cx.shapes[slot][2:]
            cx.release(conv.Tile(slot, 0, rows, 0, width))
        return result
    return emit_local


def _recip(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, data: ctx.binary('recip_exact', data), steps=0)


def _inverse_norm(cx, square):
    safe = cx.select(cx.binary('lt', square, 2.**-126), cx.binary('fill', square, 1.), square)
    return emit_rsqrt(cx, safe, seed=lambda ctx, data: ctx.binary('rsqrt_exact', data), steps=0)


def _unit(cx, value):
    return vec._scale(cx, _inverse_norm(cx, vec.emit_dot3(cx, value, value)), value)


def _repeat(cx, value, rows):
    ones = cx.temp(rows, value.shape[1])
    cx.issue('fill', ones, ones, 1.)
    cx.issue('mul_rows', ones, ones, value)
    return ones


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for col in range(3):
        cx.issue('copy_if', result.cols(col), vector.cols(col), mask)
    return result


def _center(cx, points, weights):
    center = _sum_rows(cx, vec._scale(cx, weights, points))
    return cx.binary('sub', points, _repeat(cx, center, points.shape[0]))


@_scratch
def _prepare(cx, members, mass, rest):
    selected = cx.binary('fill', mass, 0.)
    for index in members:
        cx.issue('copy', selected.rows(index, 1), mass.rows(index, 1))
    count = _sum_rows(cx, cx.binary('greater', selected, cx.binary('fill', mass, 0.)))
    total = _sum_rows(cx, cx.binary('copy', selected))
    safe = cx.select(cx.binary('le', total, 0.), cx.binary('fill', total, 1.), total)
    weights = cx.binary('mul_rows', selected, _recip(cx, safe))
    return weights, vec._scale(cx, weights, _center(cx, rest, weights)), cx.binary('ge', count, 3.)


@_scratch
def _jacobi(cx, left, right):
    """One-sided Jacobi on both regions; rotate the right basis in tandem."""
    first, second = left.cols(0, 3), right.cols(0, 3)
    gap = cx.binary('sub', vec.emit_dot3(cx, second, second), vec.emit_dot3(cx, first, first))
    twice = cx.binary('scale', vec.emit_dot3(cx, first, second), 2.)
    signed = cx.select(cx.binary('lt', gap, 0.), cx.binary('neg', twice), twice)
    square = cx.binary('add', cx.binary('mul', gap), cx.binary('mul', twice))
    radius = cx.binary('mul', square, _inverse_norm(cx, square))
    divisor = cx.binary('add', cx.binary('abs', gap), radius)
    safe = cx.select(cx.binary('lt', square, 2.**-126), cx.binary('fill', gap, 1.), divisor)
    tangent = cx.binary('mul', signed, _recip(cx, safe))
    cosine = _inverse_norm(cx, cx.binary('offset', cx.binary('mul', tangent), 1.))
    sine = cx.binary('mul', tangent, cosine)
    rotated = cx.binary('sub', vec._scale(cx, cosine, left), vec._scale(cx, sine, right))
    cx.issue('add', right, vec._scale(cx, sine, left), vec._scale(cx, cosine, right))
    cx.issue('copy', left, rotated)
    return ()


@_scratch
def _fit(cx, points, regions):
    columns = [cx.temp(2, 6) for _ in range(3)]
    for side, (weights, weighted, _) in enumerate(regions):
        centered = _center(cx, points, weights)
        for index, column in enumerate(columns):
            moment = _sum_rows(cx, vec._scale(cx, weighted.cols(index), centered))
            cx.issue('copy', column.rows(side, 1).cols(0, 3), moment)
    for index, column in enumerate(columns):
        cx.issue('fill', column.cols(3, 3), column.cols(3, 3), 0.)
        cx.issue('fill', column.cols(index + 3), column.cols(index + 3), 1.)
    magnitude = cx.binary('abs', vec._join(cx, *(column.cols(0, 3) for column in columns)))
    maximum = cx.temp(2, 1)
    cx.issue('min_cols', maximum, cx.binary('neg', magnitude))
    scale = cx.binary('mask_bits', maximum, 0x7f800000)
    inverse = _recip(cx, cx.select(cx.binary('le', scale, 0.), cx.binary('fill', scale, 1.), scale))
    for column in columns:
        cx.issue('copy', column.cols(0, 3), vec._scale(cx, inverse, column.cols(0, 3)))
    for _ in range(4):
        for first, second in ((0, 1), (0, 2), (1, 2)):
            _jacobi(cx, columns[first], columns[second])

    for first, second in ((0, 1), (1, 2), (0, 1)):
        left, right = columns[first], columns[second]
        norms = [vec.emit_dot3(cx, col.cols(0, 3), col.cols(0, 3)) for col in (left, right)]
        swap = cx.binary('greater', norms[1], norms[0])
        old = cx.binary('copy', left)
        for index in range(6):
            cx.issue('copy_if', left.cols(index), right.cols(index), swap)
            cx.issue('copy_if', right.cols(index), old.cols(index), swap)

    bases = []
    for start in (0, 3):
        primary = _unit(cx, columns[0].cols(start, 3))
        normal = _unit(cx, vec.emit_cross(cx, primary, columns[1].cols(start, 3)))
        bases.append((primary, vec.emit_cross(cx, normal, primary), normal))
    world, material = bases
    stretches = [vec.emit_dot3(cx, world[index], columns[index].cols(0, 3)) for index in range(3)]
    parity = vec.emit_dot3(cx, material[2], columns[2].cols(3, 3))
    cx.issue('copy_if', stretches[2], cx.binary('neg', stretches[2]), cx.binary('lt', parity, 0.))
    gaps = vec._join(cx, *(cx.binary('add', stretches[index - 1], stretches[index - 2]) for index in range(3)))
    fitted = cx.binary('greater', gaps.cols(0), cx.binary('scale', gaps.cols(2), 3 * _EPS))
    basis = vec._join(cx, *world)
    rotation = vec.emit_mat_mat(cx, vec.emit_mat_t(cx, basis), vec._join(cx, *material))
    return rotation, basis, gaps, fitted, inverse


@_scratch
def _tangent(cx, axis):
    absolute = cx.binary('abs', axis)
    minimum = cx.temp(1, 1)
    cx.issue('min_cols', minimum, absolute)
    seed = cx.binary('fill', axis, 0.)
    for index in reversed(range(3)):
        candidate = cx.binary('fill', axis, 0.)
        cx.issue('fill', candidate.cols(index), candidate.cols(index), 1.)
        choose = cx.binary('le', cx.binary('sub', absolute.cols(index), minimum), 0.)
        for col in range(3):
            cx.issue('copy_if', seed.cols(col), candidate.cols(col), choose)
    return vec.emit_cross(cx, axis, seed)


@_scratch
def _measure(cx, points, regions, axis, tangent, previous, history):
    rotation, basis, gaps, fitted, inverse = _fit(cx, points, regions)
    directions = vec.emit_mat_vec(cx, rotation, axis)
    rays = vec.emit_mat_vec(cx, rotation, tangent)
    bisector = cx.binary('add', directions.rows(0, 1), directions.rows(1, 1))
    denominator = cx.binary('scale', vec.emit_dot3(cx, bisector, bisector), .5)
    regular = cx.binary('greater', denominator, cx.binary('fill', denominator, 16 * _EPS))
    for side, (_, _, enough) in enumerate(regions):
        cx.issue('mul', regular, regular, enough)
        cx.issue('mul', regular, regular, fitted.rows(side, 1))
    spin = vec._scale(cx, _recip(cx, cx.select(regular, denominator, 1.)), bisector)
    left, right = rays.rows(0, 1), rays.rows(1, 1)
    moved = cx.binary('sub', left, vec._scale(cx, vec.emit_dot3(cx, left, bisector), spin))
    sine = vec.emit_dot3(cx, directions.rows(1, 1), vec.emit_cross(cx, moved, right))
    principal = emit_atan2(cx, sine, vec.emit_dot3(cx, moved, right))
    cx.issue('copy_if', principal, cx.binary('neg', principal), cx.binary('le', principal, -pi))
    _unwrap(cx, principal, cx.select(history, previous, principal))
    angle = cx.select(regular, principal, 0.)

    local = vec.emit_mat_vec(cx, basis, _repeat(cx, spin, 2))
    safe = cx.select(_repeat(cx, vec._join(cx, regular, regular, regular), 2), gaps, 1.)
    dual = vec.emit_mat_t_vec(cx, basis, cx.binary('mul', local, _recip(cx, safe)))
    dual = vec._scale(cx, inverse, dual)
    blocks = []
    for side, (_, weighted, _) in enumerate(regions):
        arms = vec.emit_mat_vec(cx, _repeat(cx, rotation.rows(side, 1), points.shape[0]), weighted)
        blocks.append(vec.emit_cross(cx, _repeat(cx, dual.rows(side, 1), points.shape[0]), arms))
    gradient = _masked(cx, _repeat(cx, regular, points.shape[0]), cx.binary('sub', blocks[1], blocks[0]))
    return angle, regular, gradient


@_scratch
def _project(cx, points, gradient, inverse, angle, multiplier, alpha, final):
    response = _sum_rows(cx, cx.binary('mul', inverse, vec.emit_dot3(cx, gradient, gradient)))
    mobile = cx.binary('greater', response, cx.binary('fill', response, 0.))
    active = cx.select(mobile, multiplier, 0.)
    if final:
        return active, cx.binary('le', mobile, 0.)
    free = cx.binary('sub', angle, cx.binary('mul', response, active))
    lower, upper = cx.fields['lower'], cx.fields['upper']
    target = cx.select(cx.binary('greater', lower, free), lower, free)
    cx.issue('copy_if', target, upper, cx.binary('greater', free, upper))
    divisor = cx.select(mobile, cx.binary('add', response, alpha), 1.)
    updated = cx.select(mobile, cx.binary('mul', cx.binary('sub', target, free), _recip(cx, divisor)), 0.)
    change = cx.binary('sub', updated, active)
    scale = cx.binary('mul_rows', inverse, change)
    candidate = vec.emit_scale_add(cx, points, scale, gradient)
    move = cx.binary('greater', cx.binary('abs', scale), cx.binary('fill', scale, 0.))
    for col in range(3):
        cx.issue('copy_if', points.cols(col), candidate.cols(col), move)
    return updated, mobile


@_scratch
def _solve(cx, model):
    membership, iterations = model
    fields = cx.fields
    step, original = fields['timestep'], fields['position']
    valid, fixed = fields['valid'], fields['fixed']
    mass = cx.select(valid, fields['mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.select(fixed, zero, cx.binary('greater', mass, zero))
    inverse = cx.select(dynamic, _recip(cx, cx.select(dynamic, mass, 1.)), 0.)
    speed = cx.binary('add', fields['velocity'], cx.binary('mul_rows', fields['acceleration'], step))
    trial = cx.binary('add', original, cx.binary('mul_rows', speed, step))
    for col in range(3):
        cx.issue('copy_if', trial.cols(col), original.cols(col), fixed)
    predicted = _masked(cx, valid, trial)
    points = cx.binary('copy', predicted)
    rest = _masked(cx, valid, fields['rest_position'])
    regions = [_prepare(cx, members, mass, rest) for members in membership]
    magnitude = cx.binary('abs', fields['axis'])
    maximum = cx.temp(1, 1)
    cx.issue('min_cols', maximum, cx.binary('neg', magnitude))
    axis = _unit(cx, vec._scale(cx, _recip(cx, cx.binary('neg', maximum)), fields['axis']))
    tangent = _repeat(cx, _tangent(cx, axis), 2)
    axis = _repeat(cx, axis, 2)
    angle, history = fields['previous_angle'], fields['history_valid']
    multiplier = cx.binary('fill', angle, 0.)
    alpha = cx.binary('mul', fields['compliance'], _recip(cx, cx.binary('mul', step.cols(0)))) if iterations else None
    for iteration in range(iterations + 1):
        previous, tracked, old = angle, history, multiplier
        angle, history, gradient = _measure(cx, points, regions, axis, tangent, previous, tracked)
        if iteration:
            vec._release(cx, previous, tracked)
        multiplier, status = _project(cx, points, gradient, inverse, angle, old, alpha, iteration == iterations)
        cx.release(old)
        if iteration == iterations:
            break
        vec._release(cx, gradient, status)
    velocity = _masked(cx, dynamic, cx.binary('mul_rows', cx.binary('sub', points, original), _recip(cx, step)))
    return predicted, points, velocity, angle, history, gradient, multiplier, status


def emit(cx, model, constants):
    for name, value in zip(BINDING.writes, _solve(cx, model), strict=True):
        if name in _FLAGS:
            cx.fields[name] = cx.temp(1, 1, nl.int32)
            cx.issue('copy', cx.fields[name], value)
            cx.release(value)
        else:
            cx.fields[name] = value


def build(membership, iterations, G=1):
    """Specialize shared (2,P) membership and rounds. Replicate timestep across xyz."""
    membership = np.asarray(membership)
    if membership.ndim != 2 or membership.shape[0] != 2 or not membership.shape[1] or membership.dtype != np.bool_:
        raise ValueError('expected boolean membership (2,P), P > 0')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    for name in BINDING.reads:
        rows = membership.shape[1] if name in BINDING.reads[1:8] else 1
        width = 3 if name in ('position', 'velocity', 'acceleration', 'rest_position', 'axis', 'timestep') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _FLAGS else nl.float32)
    emit(cx, ([np.flatnonzero(row).tolist() for row in membership], int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def region_twist(timestep, position, velocity, acceleration, mass, rest_position, fixed, valid,
                     axis, lower, upper, compliance, previous_angle, history_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, mass, rest_position, fixed,
                                       valid, axis, lower, upper, compliance, previous_angle, history_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    types = tuple(np.int32 if name in _FLAGS else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       region_twist, shapes[:inputs], types)
