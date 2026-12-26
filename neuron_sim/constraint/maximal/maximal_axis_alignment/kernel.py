"""Two-body angular projection on independent maximal-coordinate pairs."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_axis_alignment',
                  ('xpos', 'xquat', 'local_axis', 'velocity', 'omega', 'inv_inertia',
                   'beta', 'dt', 'compliance', 'valid'),
                  ('axes', 'tangents', 'error', 'relative_velocity', 'bias', 'response', 'impulse',
                   'angular_impulse', 'velocity', 'omega', 'xpos', 'xquat', 'no_response'))


def _basis(cx, unit, rotation):
    use_y = cx.binary('abs', unit.cols(1))
    cx.issue('lt', use_y, use_y, .5)
    seed = cx.binary('fill', unit, 0.)
    cx.issue('copy', seed.cols(1), use_y)
    cx.issue('lt', seed.cols(2), use_y, .5)
    projection = cx.select(use_y, unit.cols(1), unit.cols(2))
    cx.issue('neg', projection, projection)
    residual = _math.emit_scale_add(cx, seed, projection, unit)
    first, length = emit_normalize3(cx, residual)
    second = _math.emit_cross(cx, unit, first)
    result = [_math.emit_mat_vec(cx, rotation, vector) for vector in (first, second)]
    _math._release(cx, use_y, seed, projection, residual, first, length, second)
    return result


def _geometry(cx, xquat, local_axis, inv_inertia, valid):
    axes, inverse = [], []
    active = cx.binary('fill', valid, 0.)
    one = cx.binary('fill', active, 1.)
    cx.issue('copy_if', active, one, valid)
    cx.release(one)
    for side in range(2):
        rotation = _math.emit_quat_to_mat(cx, xquat.cols(4 * side, 4))
        unit, length = emit_normalize3(cx, local_axis.cols(3 * side, 3))
        cx.issue('ge', length, length, 1e-15)
        cx.issue('mul', active, active, length)
        axes.append(_math.emit_mat_vec(cx, rotation, unit))
        if side == 0:
            tangents = _basis(cx, unit, rotation)
        left = _math.emit_mat_mat(cx, rotation, inv_inertia.cols(9 * side, 9))
        transpose = _math.emit_mat_t(cx, rotation)
        inverse.append(_math.emit_mat_mat(cx, left, transpose))
        _math._release(cx, rotation, unit, length, left, transpose)
    normal = _math.emit_cross(cx, *axes)
    cosine = _math.emit_dot3(cx, *axes)
    direction, sine = emit_normalize3(cx, normal)
    angle = emit_atan2(cx, sine, cosine)
    small = cx.binary('le', sine, 2.**-11.5)
    allowed = cx.binary('ge', cosine, 0.)
    cx.issue('mul', allowed, active, allowed)
    cx.issue('copy_if', active, allowed, small)
    cx.release(direction)
    nonzero = cx.binary('ge', sine, 2.**-126)
    scale = emit_recip_or(cx, sine, nonzero, 1.)
    cx.issue('mul', scale, scale, angle)
    error = cx.temp(1, 2)
    for row, tangent in enumerate(tangents):
        component = _math.emit_dot3(cx, tangent, normal)
        cx.issue('mul', error.cols(row), component, scale)
        cx.release(component)
    _math._release(cx, normal, cosine, sine, angle, small, allowed, nonzero, scale)
    return axes, tangents, inverse, error, active


def _response(cx, inverse, tangents, softness, active):
    total = cx.binary('add', *inverse)
    response = cx.temp(2, 2)
    for row, tangent in enumerate(tangents):
        projected = _math.emit_mat_t_vec(cx, total, tangent)
        for col, direction in enumerate(tangents):
            value = _math.emit_dot3(cx, projected, direction)
            cx.issue('copy', response.rows(row, 1).cols(col), value)
            cx.release(value)
        cx.release(projected)
    cx.release(total)
    first, second = response.rows(0, 1).cols(0), response.rows(1, 1).cols(1)
    cross = response.rows(1, 1).cols(0)
    determinant = cx.binary('mul', first, second)
    square = cx.binary('mul', cross, cross)
    cx.issue('sub', determinant, determinant, square)
    trace = cx.binary('add', first, second)
    cx.issue('mul', trace, trace, trace)
    cutoff = 2.**-22
    cx.issue('scale', trace, trace, cutoff / (1 + cutoff)**2)
    rank = cx.binary('greater', determinant, trace)
    cx.issue('mul', active, active, rank)
    _math._release(cx, determinant, square, trace, rank)
    for diagonal in (first, second):
        cx.issue('add', diagonal, diagonal, softness)
    lower = cx.temp(2, 2)
    for row in range(2):
        for col in range(2):
            target = lower.rows(row, 1).cols(col)
            cx.issue('fill', target, target, float(row == col))
            cx.issue('copy_if', target, response.rows(row, 1).cols(col), active)
    pivots, failed = _chol.emit_factor(cx, lower)
    cx.issue('lt', failed, failed, .5)
    cx.issue('mul', active, active, failed)
    cx.release(failed)
    return response, lower, pivots


def _advance(cx, moving, position, quat, velocity, omega, inverse, angular, step):
    change = _math.emit_mat_vec(cx, inverse, angular)
    spin = cx.binary('add', omega, change)
    axis, speed = emit_normalize3(cx, spin)
    cx.issue('mul', speed, speed, step)
    delta = _math.emit_axis_angle_to_quat(cx, axis, speed)
    product = _math.emit_quat_mul(cx, delta, quat)
    orientation = _math._normalize_quat(cx, product)
    drift = _math.emit_scale_add(cx, position, step, velocity)
    for original, updated in ((position, drift), (quat, orientation), (omega, spin)):
        for col in range(original.shape[1]):
            cx.issue('copy_if', original.cols(col), updated.cols(col), moving)
    _math._release(cx, change, spin, axis, speed, delta, product, orientation, drift)


def emit(cx, xpos, xquat, local_axis, velocity, omega, inv_inertia, beta, dt, compliance, valid):
    """Borrow resident inputs; return owned tiles in BINDING order."""
    axes, tangents, inverse, error, active = _geometry(cx, xquat, local_axis, inv_inertia, valid)
    step = cx.select(valid, dt, 1.)
    rate = emit_recip(cx, step)
    softness = cx.select(valid, compliance, 0.)
    for _ in range(2):
        cx.issue('mul', softness, softness, rate)
    response, lower, pivots = _response(cx, inverse, tangents, softness, active)
    gain = cx.select(active, beta, 0.)
    cx.issue('mul', gain, gain, rate)
    bias = _math._scale(cx, gain, error)
    difference = cx.binary('sub', omega.cols(3, 3), omega.cols(0, 3))
    relative = cx.temp(1, 2)
    impulse = cx.temp(2, 1)
    for row, tangent in enumerate(tangents):
        component = _math.emit_dot3(cx, tangent, difference)
        cx.issue('copy', relative.cols(row), component)
        cx.issue('add', component, component, bias.cols(row))
        cx.issue('neg', component, component)
        target = impulse.rows(row, 1)
        cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, component, active)
        cx.release(component)
    _chol.emit_solve(cx, lower, pivots, impulse)
    _math._release(cx, lower, pivots, rate, softness, gain, difference)
    first = _math._scale(cx, impulse.rows(0, 1), tangents[0])
    moment = _math.emit_scale_add(cx, first, impulse.rows(1, 1), tangents[1])
    opposite = cx.binary('neg', moment)
    angular = _math._join(cx, opposite, moment)
    _math._release(cx, first, moment, opposite)
    position, orientation, spin = (cx.binary('copy', tile) for tile in (xpos, xquat, omega))
    for side in range(2):
        moving = cx.binary('fill', active, 0.)
        magnitude = cx.binary('mask_bits', inv_inertia.cols(side * 9, 9), 0x7fffffff)
        for col in range(9):
            cx.issue('copy_if', moving, active, magnitude.cols(col))
        offset = side * 3
        _advance(cx, moving, position.cols(offset, 3), orientation.cols(side * 4, 4),
                 velocity.cols(offset, 3), spin.cols(offset, 3), inverse[side], angular.cols(offset, 3), step)
        _math._release(cx, moving, magnitude, inverse[side])
    disabled = cx.temp(1, 1, nl.int32)
    cx.issue('lt', disabled, active, .5)
    packed = (_math._join(cx, *axes), _math._join(cx, *tangents))
    _math._release(cx, step, active, *axes, *tangents)
    return (*packed, error, relative, bias, response, impulse, angular, cx.binary('copy', velocity),
            spin, position, orientation, disabled)


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for width in (6, 8, 6, 6, 6, 18, 1, 1, 1)]
    inputs.append(cx.temp(1, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, local_axis, velocity, omega, inv_inertia, beta, dt, compliance, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, local_axis, velocity, omega, inv_inertia,
                                        beta, dt, compliance, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 9 + (np.int32,))
