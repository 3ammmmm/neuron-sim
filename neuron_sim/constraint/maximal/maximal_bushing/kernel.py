"""Resident two-body bushing and world-space semi-implicit step."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_bushing',
                  ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'local_pos', 'local_quat',
                   'stiffness', 'damping', 'dt', 'fixed', 'valid'),
                  ('error', 'relative_velocity', 'wrench', 'force', 'torque', 'elastic_energy',
                   'dissipation_rate', 'dissipated_energy', 'velocity', 'omega', 'xpos', 'xquat'))
BushingResult = namedtuple('BushingResult', BINDING.writes)
_INPUTS = ((2, 3), (2, 4), (2, 3), (2, 3), (2,), (2, 3, 3), (2, 3), (2, 4), (6, 6), (6, 6), (), (2,), ())
_OUTPUTS = ((6,), (6,), (6,), (2, 3), (2, 3), (), (), (), (2, 3), (2, 3), (2, 3), (2, 4))


def _difference(cx, pair):
    return cx.binary('sub', pair.rows(1, 1), pair.rows(0, 1))


def _rotation_vector(cx, inverse, other):
    delta = _math.emit_quat_mul(cx, inverse, other)
    largest = cx.binary('copy', delta.cols(1))
    magnitude = cx.binary('abs', delta)
    for col in (2, 3):
        previous = cx.binary('abs', largest)
        larger = cx.binary('greater', magnitude.cols(col), previous)
        cx.issue('copy_if', largest, delta.cols(col), larger)
        _math._release(cx, previous, larger)
    cx.issue('copy_if', largest, delta.cols(0), magnitude.cols(0))
    reverse = cx.binary('lt', largest, 0.)
    axis, length = emit_normalize3(cx, delta.cols(1, 3))
    angle = emit_atan2(cx, length, magnitude.cols(0))
    cx.issue('scale', angle, angle, 2.)
    negative = cx.binary('neg', angle)
    cx.issue('copy_if', angle, negative, reverse)
    result = _math._scale(cx, angle, axis)
    _math._release(cx, delta, largest, magnitude, reverse, axis, length, angle, negative)
    return result


def _response(cx, matrix, vector):
    products = cx.binary('mul_rows', matrix, vector)
    sums = cx.temp(6, 1)
    cx.issue('sum_cols', sums, products)
    result = cx.temp(1, 6)
    for col in range(6):
        cx.issue('copy', result.cols(col), sums.rows(col, 1))
    terms = cx.binary('mul', result, vector)
    work = cx.temp(1, 1)
    cx.issue('sum_cols', work, terms)
    _math._release(cx, products, sums, terms)
    return result, work


def _opposite(cx, load):
    pair = cx.temp(2, 3)
    cx.issue('neg', pair.rows(0, 1), load)
    cx.issue('copy', pair.rows(1, 1), load)
    cx.release(load)
    return pair


def _solve(cx, inertia, rhs, dynamic):
    """Parallel LDL elimination on the two body-frame SPD tensors."""
    matrix = cx.binary('fill', inertia, 0.)
    for col in (0, 4, 8):
        cx.issue('fill', matrix.cols(col), matrix.cols(col), 1.)
    for col in (0, 3, 4, 6, 7, 8):
        cx.issue('copy_if', matrix.cols(col), inertia.cols(col), dynamic)
    result = cx.binary('copy', rhs)
    term = cx.temp(2, 1)
    for pivot in range(3):
        inverse = emit_recip(cx, matrix.cols(4 * pivot))
        for row in range(2, pivot, -1):
            lower = matrix.cols(3 * row + pivot)
            factor = cx.binary('mul', lower, inverse)
            for col in range(pivot + 1, row + 1):
                target = matrix.cols(3 * row + col)
                cx.issue('mul', term, factor, matrix.cols(3 * col + pivot))
                cx.issue('sub', target, target, term)
            cx.issue('mul', term, factor, result.cols(pivot))
            cx.issue('sub', result.cols(row), result.cols(row), term)
            cx.issue('copy', lower, factor)
            cx.release(factor)
        cx.issue('mul', result.cols(pivot), result.cols(pivot), inverse)
        cx.release(inverse)
    for row in (1, 0):
        for col in range(row + 1, 3):
            cx.issue('mul', term, matrix.cols(3 * col + row), result.cols(col))
            cx.issue('sub', result.cols(row), result.cols(row), term)
    _math._release(cx, matrix, term)
    return result


def _advance(cx, xpos, xquat, velocity, omega, mass, inertia, force, torque, dt, fixed):
    static = cx.binary('le', mass, 0.)
    one = cx.binary('fill', mass, 1.)
    cx.issue('copy_if', static, one, fixed)
    dynamic = cx.binary('le', static, 0.)
    safe = cx.select(dynamic, mass, 1.)
    inverse = emit_recip(cx, safe)
    step = cx.temp(2, 1)
    for side in range(2):
        cx.issue('copy', step.rows(side, 1), dt)
    cx.issue('mul', inverse, inverse, step)
    linear = _math.emit_scale_add(cx, velocity, inverse, force)
    position = _math.emit_scale_add(cx, xpos, step, linear)
    _math._release(cx, one, safe, inverse)

    rotation = _math.emit_quat_to_mat(cx, xquat)
    local_spin = _math.emit_mat_t_vec(cx, rotation, omega)
    momentum = _math.emit_mat_vec(cx, inertia, local_spin)
    gyro = _math.emit_cross(cx, local_spin, momentum)
    net = _math.emit_mat_t_vec(cx, rotation, torque)
    cx.issue('sub', net, net, gyro)
    _math._release(cx, local_spin, momentum, gyro)
    local_alpha = _solve(cx, inertia, net, dynamic)
    alpha = _math.emit_mat_vec(cx, rotation, local_alpha)
    spin = _math.emit_scale_add(cx, omega, step, alpha)
    _math._release(cx, rotation, net, local_alpha, alpha)
    axis, speed = emit_normalize3(cx, spin)
    cx.issue('mul', speed, speed, step)
    delta = _math.emit_axis_angle_to_quat(cx, axis, speed)
    updated = _math.emit_quat_mul(cx, delta, xquat)
    orientation = _math._normalize_quat(cx, updated)
    _math._release(cx, step, axis, speed, delta, updated)
    for output, original in ((linear, velocity), (spin, omega), (position, xpos), (orientation, xquat)):
        for col in range(output.shape[1]):
            cx.issue('copy_if', output.cols(col), original.cols(col), static)
    _math._release(cx, static, dynamic)
    return linear, spin, position, orientation


def emit(cx, xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat,
         stiffness, damping, dt, fixed, valid):
    frame = _math.emit_quat_mul(cx, xquat, local_quat)
    inverse = _math.emit_quat_inv(cx, frame.rows(0, 1))
    rotation = _rotation_vector(cx, inverse, frame.rows(1, 1))
    mounts = _math.emit_rotate(cx, local_pos, xquat)
    arm = cx.temp(2, 3)
    separation = _difference(cx, xpos)
    cx.issue('add', arm.rows(0, 1), separation, mounts.rows(1, 1))
    cx.issue('copy', arm.rows(1, 1), mounts.rows(1, 1))
    cx.issue('sub', separation, arm.rows(0, 1), mounts.rows(0, 1))
    offset = _math.emit_rotate(cx, separation, inverse)
    error = _math._join(cx, offset, rotation)
    _math._release(cx, mounts, separation, offset, rotation)
    speed = _math.emit_cross(cx, omega, arm)
    cx.issue('add', speed, speed, velocity)
    twist = []
    for field in (speed, omega):
        difference = _difference(cx, field)
        twist.append(_math.emit_rotate(cx, difference, inverse))
        cx.release(difference)
    relative = _math._join(cx, *twist)
    _math._release(cx, speed, inverse, *twist)

    elastic, potential = _response(cx, stiffness, error)
    viscous, power = _response(cx, damping, relative)
    energy = cx.select(valid, potential, 0.)
    loss = cx.select(valid, power, 0.)
    cx.issue('scale', energy, energy, .5)
    dissipated = cx.binary('mul', dt, loss)
    cx.issue('neg', elastic, elastic)
    cx.issue('sub', elastic, elastic, viscous)
    wrench = cx.binary('fill', elastic, 0.)
    for col in range(6):
        cx.issue('copy_if', wrench.cols(col), elastic.cols(col), valid)
    _math._release(cx, elastic, viscous, potential, power)
    force, torque = (_opposite(cx, _math.emit_rotate(cx, wrench.cols(col, 3), frame.rows(0, 1))) for col in (0, 3))
    moment = _math.emit_cross(cx, arm, force)
    cx.issue('add', torque, torque, moment)
    _math._release(cx, moment, arm, frame)
    state = _advance(cx, xpos, xquat, velocity, omega, mass, inertia, force, torque, dt, fixed)
    return error, relative, wrench, force, torque, energy, loss, dissipated, *state


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(*shape) for shape in ((2, 3), (2, 4), (2, 3), (2, 3), (2, 1), (2, 9),
                                            (2, 3), (2, 4), (6, 6), (6, 6), (1, 1))]
    inputs.extend((cx.temp(2, 1, nl.int32), cx.temp(1, 1, nl.int32)))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat,
               stiffness, damping, dt, fixed, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat,
                                        stiffness, damping, dt, fixed, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 11 + (np.int32,) * 2)


def run(xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat,
        stiffness, damping, dt, fixed=False, valid=True, *, G=1):
    """Broadcast host inputs, launch physical batches and strip padding."""
    values = (xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat, stiffness, damping, dt, fixed, valid)
    nenv = len(xpos)
    data = SimpleNamespace(nenv=nenv)
    for index, (name, value, shape) in enumerate(zip(BINDING.reads, values, _INPUTS, strict=True)):
        array = np.asarray(value, dtype=np.float32 if index < 11 else None)
        if index >= 11 and array.dtype != np.bool_:
            raise ValueError('expected boolean masks')
        setattr(data, name, np.broadcast_to(array, (nenv, *shape)))
    if not nenv:
        return BushingResult(*(np.empty((0, *shape), np.float32) for shape in _OUTPUTS))
    kernel = build(G=G)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return BushingResult(*(np.concatenate(parts).reshape(-1, *shape)[:nenv]
                           for parts, shape in zip(zip(*batches, strict=True), _OUTPUTS, strict=True)))
