"""Voltage-constrained coupled implicit PD on resident float32 tiles."""

from collections import namedtuple
from math import factorial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'pd_voltage_envelope',
    ('inertia', 'qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied', 'timestep',
     'previous', 'resistance', 'inductance', 'torque_constant', 'voltage_limit', 'current_limit'),
    ('back_emf', 'current_min', 'current_max', 'force_min', 'force_max', 'actuator_force', 'current',
     'voltage', 'qacc', 'actuator_velocity', 'electrical_power', 'electrical_work'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
VoltagePDResult = namedtuple('VoltagePDResult', BINDING.writes)


def _divide(cx, value, denominator):
    inverse = emit_recip(cx, denominator, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    cx.issue('mul', value, value, inverse)
    cx.release(inverse)


def _decay(cx, exponent):
    """Evaluate exp and expm1 together by quarter-range reduction and two doublings."""
    small = cx.binary('ge', exponent, -4.)
    argument = cx.select(small, exponent, 0.)
    cx.issue('scale', argument, argument, 0.25)
    series = cx.binary('fill', argument, 1. / factorial(11))
    for degree in range(10, 0, -1):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, 1. / factorial(degree))
    cx.issue('mul', series, series, argument)
    cx.release(argument)
    factor = cx.binary('offset', series, 1.)
    for _ in range(2):
        multiplier = cx.binary('offset', factor, 1.)
        cx.issue('mul', series, series, multiplier)
        cx.release(multiplier)
        cx.issue('mul', factor, factor, factor)
    decay = emit_exp(cx, exponent)
    response = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', decay, factor, small)
    cx.issue('copy_if', response, series, small)
    cx.release(factor)
    cx.release(series)
    cx.release(small)
    cx.issue('neg', response, response)
    return decay, response


def _winding(cx, dt, resistance, inductance, previous):
    """Return retained current and voltage response, including zero inductance."""
    static = cx.binary('le', inductance, 0.)
    safe = cx.select(static, resistance, inductance)
    exponent = cx.binary('mul', dt, resistance)
    _divide(cx, exponent, safe)
    cx.release(safe)
    cx.issue('neg', exponent, exponent)
    decay, response = _decay(cx, exponent)
    cx.release(exponent)
    zero = cx.binary('fill', decay, 0.)
    cx.issue('copy_if', decay, zero, static)
    cx.release(zero)
    retained = cx.binary('mul', previous, decay)
    cx.release(decay)
    one = cx.binary('fill', response, 1.)
    cx.issue('copy_if', response, one, static)
    cx.release(one)
    cx.release(static)
    _divide(cx, response, resistance)
    return retained, response


def _clip(cx, dest, value, low, high):
    mask = cx.binary('greater', low, value)
    if dest != value:
        cx.issue('copy', dest, value)
    cx.issue('copy_if', dest, low, mask)
    cx.issue('greater', mask, dest, high)
    cx.issue('copy_if', dest, high, mask)
    cx.release(mask)


def _solve(cx, inertia, rhs, diagonal=None):
    matrix = cx.binary('copy', inertia)
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            entry = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', entry, entry, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    cx.release(failed)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)
    cx.release(matrix)


def _scan(cx, rounds):
    fields = cx.fields
    inertia, pos, vel, goal, speed, kp, kd, load, dt = (fields[name] for name in BINDING.reads[:9])
    low, high, force, acc = (fields[name] for name in ('force_min', 'force_max', 'actuator_force', 'qacc'))
    bias = cx.binary('sub', goal, pos)
    scratch = cx.binary('mul', dt, vel)
    cx.issue('sub', bias, bias, scratch)
    cx.issue('mul', bias, kp, bias)
    cx.issue('sub', scratch, speed, vel)
    cx.issue('mul', scratch, kd, scratch)
    cx.issue('add', bias, bias, scratch)
    feedback = cx.binary('mul', dt, kp)
    cx.issue('add', feedback, kd, feedback)
    cx.issue('mul', feedback, dt, feedback)
    free = cx.binary('fill', bias, 1.)
    cx.issue('fill', force, force, 0.)
    for _ in range(rounds):
        cx.issue('copy_if', force, bias, free)
        cx.issue('add', acc, load, force)
        cx.issue('mul', scratch, free, feedback)
        _solve(cx, inertia, acc, scratch)
        cx.issue('mul', scratch, feedback, acc)
        cx.issue('sub', scratch, bias, scratch)
        cx.issue('greater', free, scratch, low)
        cx.issue('copy', acc, low)
        cx.issue('copy_if', acc, scratch, free)
        cx.issue('greater', scratch, high, scratch)
        cx.issue('mul', free, free, scratch)
        cx.issue('copy', force, high)
        cx.issue('copy_if', force, acc, scratch)
    for tile in (bias, scratch, feedback, free):
        cx.release(tile)
    cx.issue('add', acc, load, force)
    _solve(cx, inertia, acc)
    velocity = fields['actuator_velocity']
    cx.issue('mul', velocity, dt, acc)
    cx.issue('add', velocity, vel, velocity)


def _endpoints(cx, dest, key, low, high, left, right):
    """Select exact endpoint values, with the lower bound winning ties."""
    inside = cx.binary('greater', high, key)
    value = cx.select(inside, dest, right)
    cx.issue('greater', inside, key, low)
    cx.issue('copy', dest, left)
    cx.issue('copy_if', dest, value, inside)
    cx.release(value)
    cx.release(inside)


def emit(cx, model, constants, *, rounds=8):
    fields = cx.fields
    dt, previous, resistance, inductance, constant, rail, limit = (fields[name] for name in BINDING.reads[8:])
    emf, lower, upper, minimum, maximum, force, current, voltage = (fields[name] for name in BINDING.writes[:8])
    cx.issue('mul', emf, constant, fields['qvel'])
    retained, response = _winding(cx, dt, resistance, inductance, previous)
    negative = cx.binary('neg', rail)
    floor = cx.binary('neg', limit)
    raw = []
    for terminal, bound, torque in ((negative, lower, minimum), (rail, upper, maximum)):
        amps = cx.binary('sub', terminal, emf)
        cx.issue('mul', amps, response, amps)
        cx.issue('add', amps, retained, amps)
        raw.append(amps)
        _clip(cx, bound, amps, floor, limit)
        cx.issue('mul', torque, constant, bound)
    cx.release(floor)
    _scan(cx, rounds)
    cx.issue('copy', current, force)
    _divide(cx, current, constant)
    _endpoints(cx, current, force, minimum, maximum, lower, upper)
    cx.issue('sub', voltage, current, retained)
    _divide(cx, voltage, response)
    cx.issue('add', voltage, emf, voltage)
    _clip(cx, voltage, voltage, negative, rail)
    _endpoints(cx, voltage, current, *raw, negative, rail)
    for tile in (*raw, negative, retained, response):
        cx.release(tile)
    power = fields['electrical_power']
    cx.issue('mul', power, voltage, current)
    cx.issue('mul', fields['electrical_work'], dt, power)


def build(m=None, G=1, *, nv=None, rounds=8):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size, rounds), lambda: build(G=G, nv=size, rounds=rounds))
    if type(nv) is not int or nv < 1 or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError('expected positive integer nv and rounds')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(nv, nv if name == 'inertia' else 1)
    emit(cx, m, (), rounds=rounds)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               previous, resistance, inductance, torque_constant, voltage_limit, current_limit):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                  previous, resistance, inductance, torque_constant, voltage_limit, current_limit)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         previous, resistance, inductance, torque_constant, voltage_limit, current_limit):
    """Pack valid SPD systems, broadcasting only input shapes on the host."""
    matrix = np.asarray(inertia, np.float32)
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:
        raise ValueError('expected a batch of square inertia matrices')
    shape = matrix.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    axes = (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, dt,
            previous, resistance, inductance, torque_constant, voltage_limit, current_limit)
    inputs = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in axes]
    return _Data(shape[0], np.float32, matrix, *inputs, *(np.empty(shape, np.float32) for _ in BINDING.writes))


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         previous, resistance, inductance, torque_constant, voltage_limit, current_limit, rounds=8):
    data = bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                previous, resistance, inductance, torque_constant, voltage_limit, current_limit)
    result = build(nv=data.inertia.shape[1], rounds=rounds).simulate(data)
    return VoltagePDResult(*(getattr(result, name) for name in BINDING.writes))
