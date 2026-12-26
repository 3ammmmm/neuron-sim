"""World-space projection of a sliding pair, one independent 5x5 solve per lane."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_slider',
                  ('xpos', 'xquat', 'local_anchor', 'local_axis', 'refquat', 'velocity', 'omega',
                   'inv_inertia', 'inv_mass', 'beta', 'dt', 'valid'),
                  ('anchors', 'frame', 'displacement', 'axial_velocity', 'error', 'row_velocity', 'response',
                   'impulse', 'velocity', 'omega', 'axial_velocity_after', 'residual', 'committed'))
SliderResult = namedtuple('SliderResult', BINDING.writes)
_TAILS = ((2, 3), (3, 3), (), (), (5,), (5,), (5, 5), (5,), (2, 3), (2, 3), (), (5,), ())


def _stack(cx, *rows):
    result = cx.temp(len(rows), rows[0].shape[1])
    for index, row in enumerate(rows):
        cx.issue('copy', result.rows(index, 1), row)
    return result


def _frame(cx, axis, quat):
    direction, length = emit_normalize3(cx, axis)
    cx.release(length)
    use_y = cx.binary('abs', direction.cols(1))
    cx.issue('lt', use_y, use_y, .5)
    seed = cx.binary('fill', direction, 0.)
    cx.issue('copy', seed.cols(1), use_y)
    cx.issue('offset', seed.cols(2), use_y, -1.)
    cx.issue('neg', seed.cols(2), seed.cols(2))
    projection = cx.select(use_y, direction.cols(1), direction.cols(2))
    cx.issue('neg', projection, projection)
    normal = _math.emit_scale_add(cx, seed, projection, direction)
    second, length = emit_normalize3(cx, normal)
    third = _math.emit_cross(cx, direction, second)
    basis = _stack(cx, direction, second, third)
    rotation = _stack(cx, quat, quat, quat)
    result = _math.emit_rotate(cx, basis, rotation)
    _math._release(cx, direction, use_y, seed, projection, normal, second, length, third, basis, rotation)
    return result


def _project(cx, frame, vector):
    repeated = _stack(cx, vector, vector, vector)
    values = _math.emit_dot3(cx, frame, repeated)
    cx.release(repeated)
    return values


def _rates(cx, frame, lever, velocity, omega):
    points = _math.emit_cross(cx, omega, lever)
    cx.issue('add', points, velocity, points)
    delta = cx.binary('sub', points.rows(1, 1), points.rows(0, 1))
    rates = _project(cx, frame, delta)
    spin = cx.binary('sub', omega.rows(1, 1), omega.rows(0, 1))
    axial = cx.binary('copy', rates.rows(0, 1))
    rows = _stack(cx, rates.rows(1, 1), rates.rows(2, 1), *(spin.cols(col) for col in range(3)))
    _math._release(cx, points, delta, rates, spin)
    return axial, rows


def _response(cx, frame, lever, inertia, mass):
    transverse = frame.rows(1, 2)
    total = cx.binary('add', mass.cols(0), mass.cols(1))
    response = cx.temp(5, 5)
    cx.issue('fill', response, response, 0.)
    angular = []
    for side in range(2):
        arm = lever.rows(side, 1)
        arms = _stack(cx, arm, arm)
        moment = _math.emit_cross(cx, arms, transverse)
        angular.append(moment)
        tensor = inertia.rows(side, 1)
        tensors = _stack(cx, tensor, tensor)
        weighted = _math.emit_mat_t_vec(cx, tensors, moment)
        for col in range(2):
            repeated = _stack(cx, moment.rows(col, 1), moment.rows(col, 1))
            product = _math.emit_dot3(cx, weighted, repeated)
            if side == 0:
                linear = _stack(cx, transverse.rows(col, 1), transverse.rows(col, 1))
                gram = _math.emit_dot3(cx, transverse, linear)
                cx.issue('mul_rows', response.rows(0, 2).cols(col), gram, total)
                _math._release(cx, linear, gram)
            block = response.rows(0, 2).cols(col)
            cx.issue('add', block, block, product)
            _math._release(cx, repeated, product)
        cross = response.rows(0, 2).cols(2, 3)
        cx.issue('add', cross, cross, weighted)
        for row in range(3):
            block = response.rows(row + 2, 1).cols(2, 3)
            cx.issue('add', block, block, tensor.cols(row * 3, 3))
        _math._release(cx, arms, tensors, weighted)
    for row in range(3):
        for col in range(2):
            cx.issue('copy', response.rows(row + 2, 1).cols(col), response.rows(col, 1).cols(row + 2))
    cx.release(total)
    return response, angular


def _spectral_shift(cx, response):
    """Estimate lambda_max by tr(A P)/tr(P), P proportional to A**65536."""
    power = cx.binary('copy', response)
    for step in range(17):
        trace = cx.binary('copy', power.rows(0, 1).cols(0))
        for index in range(1, 5):
            cx.issue('add', trace, trace, power.rows(index, 1).cols(index))
        inverse = emit_recip_or(cx, trace, trace, 0.)
        whole = _chol._pattern(cx, power, 5, 5, 5, 1)
        _chol._binary(cx, 'broadcast_mul', whole, whole, _chol._pattern(cx, inverse, 5, 5, 0, 0))
        _math._release(cx, inverse, trace)
        if step == 16:
            break
        square = cx.temp(5, 5)
        term = cx.temp(5, 5)
        for index in range(5):
            column = power.cols(index)
            _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, term, 5, 5, 5, 1),
                          _chol._pattern(cx, column, 5, 5, 5, 0), _chol._pattern(cx, column, 5, 5, 0, 5))
            if index == 0:
                cx.issue('copy', square, term)
            else:
                cx.issue('add', square, square, term)
        _math._release(cx, power, term)
        power = square
    cx.issue('mul', power, power, response)
    shift = cx.temp(1, 1)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, shift, 1, 1, 1, 1), _chol._pattern(cx, power, 1, 25, 25, 1), None)
    for index in range(5):
        diagonal = response.rows(index, 1).cols(index)
        larger = cx.binary('greater', diagonal, shift)
        cx.issue('copy_if', shift, diagonal, larger)
        cx.release(larger)
    cx.issue('scale', shift, shift, 5 * 2.**-23)
    cx.release(power)
    return shift


def _solve(cx, response, rows, bias, valid):
    shift = _spectral_shift(cx, response)
    lower = cx.binary('copy', response)
    for index in range(5):
        pivot = lower.rows(index, 1).cols(index)
        cx.issue('sub', pivot, pivot, shift)
    inverse, failed = _chol.emit_factor(cx, lower)
    _math._release(cx, inverse, shift)
    cx.issue('lt', failed, failed, 1.)
    active = cx.select(valid, failed, 0.)
    cx.release(failed)
    for index in range(5):
        for col in range(index + 1):
            entry = lower.rows(index, 1).cols(col)
            cx.issue('fill', entry, entry, float(index == col))
            cx.issue('copy_if', entry, response.rows(index, 1).cols(col), active)
    inverse, failed = _chol.emit_factor(cx, lower)
    cx.issue('sub', active, active, failed)
    rhs = cx.binary('neg', rows)
    cx.issue('sub', rhs, rhs, bias)
    _chol.emit_solve(cx, lower, inverse, rhs)
    impulse = cx.binary('fill', rhs, 0.)
    for index in range(5):
        cx.issue('copy_if', impulse.rows(index, 1), rhs.rows(index, 1), active)
    _math._release(cx, lower, inverse, failed, rhs)
    return impulse, active


def _update(cx, frame, angular, impulse, velocity, omega, inertia, mass, committed):
    updated = cx.binary('copy', velocity)
    spin = cx.binary('copy', omega)
    torque = _math._join(cx, *(impulse.rows(index, 1) for index in range(2, 5)))
    for side in range(2):
        force = cx.binary('fill', torque, 0.)
        moment = cx.binary('fill', torque, 0.)
        for index in range(2):
            scale = impulse.rows(index, 1)
            for target, direction in ((force, frame.rows(index + 1, 1)), (moment, angular[side].rows(index, 1))):
                term = _math._scale(cx, scale, direction)
                cx.issue('add', target, target, term)
                cx.release(term)
        cx.issue('add', moment, moment, torque)
        tensor = inertia.rows(side, 1)
        linear = _math._scale(cx, mass.cols(side), force)
        rotational = _math.emit_mat_vec(cx, tensor, moment)
        mobile = cx.binary('copy', mass.cols(side))
        for col in (0, 4, 8):
            cx.issue('add', mobile, mobile, tensor.cols(col))
        cx.issue('mul', mobile, mobile, committed)
        for output, delta in ((updated, linear), (spin, rotational)):
            row = output.rows(side, 1)
            cx.issue('sub' if side == 0 else 'add', delta, row, delta)
            for col in range(3):
                cx.issue('copy_if', row.cols(col), delta.cols(col), mobile)
        _math._release(cx, force, moment, linear, rotational, mobile)
    cx.release(torque)
    return updated, spin


def emit(cx, xpos, xquat, local_anchor, local_axis, refquat, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    lever = _math.emit_rotate(cx, local_anchor, xquat)
    anchors = cx.binary('add', xpos, lever)
    gap = cx.binary('sub', anchors.rows(1, 1), anchors.rows(0, 1))
    cx.issue('add', lever.rows(0, 1), lever.rows(0, 1), gap)
    frame = _frame(cx, local_axis, xquat.rows(0, 1))
    coordinates = _project(cx, frame, gap)
    displacement = cx.binary('copy', coordinates.rows(0, 1))
    target = _math.emit_quat_mul(cx, xquat.rows(0, 1), refquat)
    delta = _math.emit_quat_sub(cx, xquat.rows(1, 1), target)
    rotation = _math.emit_rotate(cx, delta, target)
    error = _stack(cx, coordinates.rows(1, 1), coordinates.rows(2, 1), *(rotation.cols(col) for col in range(3)))
    _math._release(cx, gap, coordinates, target, delta, rotation)
    axial, rows = _rates(cx, frame, lever, velocity, omega)
    response, angular = _response(cx, frame, lever, inv_inertia, inv_mass)
    safe_dt = cx.select(valid, dt, 1.)
    numerator = cx.select(valid, beta, 0.)
    gain = emit_div(cx, numerator, safe_dt)
    bias = cx.binary('mul_rows', error, gain)
    _math._release(cx, gain, safe_dt, numerator)
    impulse, committed = _solve(cx, response, rows, bias, valid)
    updated, spin = _update(cx, frame, angular, impulse, velocity, omega, inv_inertia, inv_mass, committed)
    after, residual = _rates(cx, frame, lever, updated, spin)
    cx.issue('add', residual, residual, bias)
    _math._release(cx, bias, lever, *angular)
    return SliderResult(anchors, frame, displacement, axial, error, rows, response, impulse, updated, spin,
                        after, residual, committed)


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(*shape) for shape in ((2, 3), (2, 4), (2, 3), (1, 3), (1, 4), (2, 3), (2, 3),
                                            (2, 9), (1, 2), (1, 1), (1, 1))]
    inputs.append(cx.temp(1, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, local_axis, refquat, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, local_anchor, local_axis, refquat, velocity, omega, inv_inertia, inv_mass,
                   beta, dt, valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.int32 if index == outputs[-1] else nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 11 + (np.int32,))


def run(xpos, xquat, local_anchor, local_axis, refquat, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    fields = locals().copy()
    count = len(xpos)
    for name in BINDING.reads[:9]:
        if fields[name].dtype != np.float32:
            raise ValueError('expected float32 inputs')
    for name in ('beta', 'dt', 'valid'):
        fields[name] = np.broadcast_to(fields[name], (count,))
    enabled = fields['valid']
    if enabled.dtype != np.bool_ or any(not step > 0 for step in fields['dt'][enabled]):
        raise ValueError('expected boolean valid and positive dt for participating pairs')
    if any(not any(axis) for axis in local_axis[enabled]):
        raise ValueError('expected a nonzero slide axis')
    if not count:
        return SliderResult(*(np.empty((0, *tail), np.float32) for tail in _TAILS[:-1]), enabled.copy())
    kernel = build()
    data = SimpleNamespace(nenv=count, **fields)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    values = [np.concatenate(parts).reshape(-1, *tail)[:count]
              for parts, tail in zip(zip(*batches, strict=True), _TAILS, strict=True)]
    values[-1] = values[-1].astype(bool)
    return SliderResult(*values)
