"""Runtime torque-speed curves for batched, dense motor transmissions."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('motor_envelope', ('actuator_moment', 'qvel', 'command', 'speed', 'drive', 'brake', 'valid'),
                  ('actuator_velocity', 'actuator_force', 'qfrc_actuator', 'shaft_power', 'saturated'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
MotorResult = namedtuple('MotorResult', BINDING.writes)


def _limit(cx, velocity, request, speed, drive, brake):
    zero = cx.binary('fill', request, 0.)
    positive = cx.binary('greater', velocity, zero)
    negative = cx.binary('lt', velocity, 0.)
    reverse = cx.binary('lt', request, 0.)
    forward = cx.binary('greater', request, zero)
    cx.release(zero)
    cx.issue('mul', positive, positive, reverse)
    cx.issue('mul', negative, negative, forward)
    cx.release(reverse)
    cx.release(forward)
    braking = cx.binary('add', positive, negative)
    cx.release(positive)
    cx.release(negative)

    magnitude = cx.binary('abs', velocity)
    tables = speed, drive, brake
    pairs = [cx.binary('copy', table.cols(offset)) for table in tables for offset in range(2)]
    for knot in range(1, speed.shape[1] - 1):
        beyond = cx.binary('greater', magnitude, speed.cols(knot))
        for index, pair in enumerate(pairs):
            cx.issue('copy_if', pair, tables[index // 2].cols(knot + index % 2), beyond)
        cx.release(beyond)
    start, end, drive_left, drive_right, brake_left, brake_right = pairs
    left = cx.select(braking, brake_left, drive_left)
    right = cx.select(braking, brake_right, drive_right)
    cx.release(braking)
    for tile in pairs[2:]:
        cx.release(tile)

    inside = cx.binary('greater', end, magnitude)
    bounded = cx.select(inside, magnitude, end)
    cx.release(magnitude)
    cx.issue('sub', bounded, bounded, start)
    cx.issue('sub', end, end, start)
    cx.release(start)
    fraction = emit_div(cx, bounded, end)
    cx.release(bounded)
    cx.release(end)
    complement = cx.binary('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    cx.issue('mul', left, left, complement)
    cx.release(complement)
    cx.issue('mul', fraction, fraction, right)
    cx.issue('add', left, left, fraction)
    cx.release(fraction)
    cx.issue('copy_if', right, left, inside)
    cx.release(inside)
    cx.release(left)
    return right


def emit(cx, actuator_moment, qvel, command, speed, drive, brake, valid):
    """Borrow input tiles; return five owned tiles in Binding order."""
    nu, nv = actuator_moment.shape
    moment = cx.temp(nu, nv)
    cx.issue('fill', moment, moment, 0.)
    for dof in range(nv):
        cx.issue('copy_if', moment.cols(dof), actuator_moment.cols(dof), valid)
    request = cx.select(valid, command, 0.)
    terms = cx.binary('mul_rows', moment, qvel)
    velocity = cx.temp(nu, 1)
    cx.issue('sum_cols', velocity, terms)
    cx.release(terms)
    limit = _limit(cx, velocity, request, speed, drive, brake)
    magnitude = cx.binary('abs', request)
    saturated = cx.temp(nu, 1, nl.int32)
    cx.issue('greater', saturated, magnitude, limit)
    cx.release(magnitude)
    negative = cx.binary('lt', request, 0.)
    lower = cx.binary('neg', limit)
    cx.issue('copy_if', limit, lower, negative)
    cx.release(lower)
    cx.release(negative)
    force = cx.select(saturated, limit, request)
    cx.release(limit)
    cx.release(request)
    power = cx.binary('mul', velocity, force)
    for dof in range(nv):
        column = moment.cols(dof)
        cx.issue('mul', column, column, force)
    load = cx.binary('copy', moment.rows(0, 1))
    for motor in range(1, nu):
        cx.issue('add', load, load, moment.rows(motor, 1))
    cx.release(moment)
    return velocity, force, load, power, saturated


def build(m=None, G=1, *, nu=1, nv=1, nk=2):
    if m is not None:
        return m.cache((__name__, G, nk), lambda: build(G=G, nu=m.nu, nv=m.nv, nk=nk))
    if any(type(size) is not int or size < 1 for size in (nu, nv, nk)) or nk < 2:
        raise ValueError('expected positive nu, nv and at least two knots')
    cx = _conv.Context(G)
    inputs = [cx.temp(nu, nv), cx.temp(1, nv), cx.temp(nu, 1)]
    inputs.extend(cx.temp(nu, nk) for _ in range(3))
    inputs.append(cx.temp(nu, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, command, speed, drive, brake, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((actuator_moment, qvel, command, speed, drive, brake, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 6 + (np.int32,))


def pack(actuator_moment, qvel, command, speed, drive, brake, valid=True):
    """Validate shared runtime tables and expose them to Kernel.batches as environment views."""
    nenv, nu, nv = actuator_moment.shape
    tables = speed, drive, brake
    if any(field.dtype != np.float32 for field in (actuator_moment, qvel, command, *tables)):
        raise ValueError('expected float32 inputs')
    if qvel.shape != (nenv, nv) or command.shape != (nenv, nu):
        raise ValueError('inconsistent velocity or command shape')
    if (speed.ndim != 2 or speed.shape[0] != nu or speed.shape[1] < 2
            or any(table.shape != speed.shape or not np.isfinite(table).all() for table in tables)):
        raise ValueError('expected matching finite (nu, nk) tables')
    if (speed[:, 0] != 0).any() or (speed[:, 1:] <= speed[:, :-1]).any():
        raise ValueError('speed knots must increase strictly from zero')
    if (drive < 0).any() or (brake < 0).any() or (drive[:, -1] != 0).any():
        raise ValueError('invalid torque limits')
    valid = np.broadcast_to(valid, command.shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')
    views = [np.broadcast_to(table, (nenv, *table.shape)) for table in tables]
    return _Data(nenv, np.float32, actuator_moment, qvel, command, *views, valid, np.empty_like(command),
                 np.empty_like(command), np.empty_like(qvel), np.empty_like(command), np.empty_like(valid))


def run(actuator_moment, qvel, command, speed, drive, brake, valid=True):
    data = pack(actuator_moment, qvel, command, speed, drive, brake, valid)
    result = build(nu=command.shape[1], nv=qvel.shape[1], nk=speed.shape[1]).simulate(data)
    return MotorResult(*(getattr(result, name) for name in BINDING.writes))
