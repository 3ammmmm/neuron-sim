"""Gain-scheduled winding control on independent environment/actuator lanes."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class CurrentHistory(NamedTuple):
    current: np.ndarray
    bias: np.ndarray
    kp: np.ndarray


class CurrentScheduleResult(NamedTuple):
    kp: np.ndarray
    ki: np.ndarray
    requested_voltage: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    actuator_force: np.ndarray
    saturated: np.ndarray
    disabled: np.ndarray
    history: CurrentHistory


BINDING = Binding('current_gain_schedule',
                  ('target', 'actuator_velocity', 'temperature', 'previous_current', 'previous_bias', 'previous_kp',
                   'timestep', 'resistance', 'inductance', 'torque_constant', 'voltage_limit', 'selected', 'enabled'),
                  (*CurrentScheduleResult._fields[:-1], 'history_current', 'history_bias', 'history_kp'))


def _weights(cx, point, grid):
    """Adjacent linear basis functions with constant extension at both ends."""
    one = cx.binary('fill', point, 1.)
    previous = one
    weights = []
    for low, high in zip(grid[:-1], grid[1:], strict=True):
        offset = cx.binary('offset', point, -float(low))
        ramp = cx.binary('scale', offset, float(1 / (high - low)))
        above = cx.binary('ge', point, float(high))
        inside = cx.binary('ge', point, float(low))
        cx.issue('copy_if', ramp, one, above)
        clipped = cx.select(inside, ramp, 0.)
        weights.append(cx.binary('sub', previous, clipped))
        _release(cx, offset, ramp, above, inside)
        if previous is not one:
            cx.release(previous)
        previous = clipped
    cx.release(one)
    return (*weights, previous)


def _interpolate(cx, speeds, temperatures, table):
    result = cx.binary('fill', speeds[0], 0.)
    for speed, row in zip(speeds, table, strict=True):
        inner = cx.binary('scale', temperatures[0], float(row[0]))
        for weight, gain in zip(temperatures[1:], row[1:], strict=True):
            term = cx.binary('scale', weight, float(gain))
            cx.issue('add', inner, inner, term)
            cx.release(term)
        cx.issue('mul', inner, inner, speed)
        cx.issue('add', result, result, inner)
        cx.release(inner)
    return result


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _advance(cx, current, velocity, voltage, dt, resistance, inductance, constant):
    op = cx.binary
    emf = op('mul', constant, velocity)
    drive = op('sub', voltage, emf)
    steady = emit_div(cx, drive, resistance, seed=_exact, steps=0)
    zero = op('fill', current, 0.)
    dynamic = op('greater', inductance, zero)
    safe = cx.select(dynamic, inductance, 1.)
    numerator = op('mul', dt, resistance)
    cx.issue('neg', numerator, numerator)
    exponent = emit_div(cx, numerator, safe, seed=_exact, steps=0)
    _release(cx, emf, drive, safe, numerator, zero)
    decay = emit_exp(cx, exponent)
    small = op('ge', exponent, -0.5)
    argument = cx.select(small, exponent, 0.)
    series = op('fill', argument, 1 / 40320)
    for coefficient in (1 / 5040, 1 / 720, 1 / 120, 1 / 24, 1 / 6, 0.5, 1.):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, coefficient)
    cx.issue('mul', series, series, argument)
    change = op('offset', decay, -1.)
    cx.issue('copy_if', change, series, small)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    cx.issue('mul', decay, current, decay)
    cx.issue('mul', change, steady, change)
    cx.issue('sub', decay, decay, change)
    cx.issue('copy_if', steady, decay, dynamic)
    _release(cx, dynamic, exponent, decay, change, series, small, argument)
    return steady


def emit(cx, inputs, speed_grid, temperature_grid, kp_table, ki_table):
    op = cx.binary
    dt, resistance, inductance, constant, limit, selected, enabled = inputs[6:]
    rows, switches = op('copy', selected), op('copy', enabled)
    active = op('mul', rows, switches)
    disabled = op('sub', rows, active)
    _release(cx, rows, switches)
    command, velocity, heat, current, bias, old = (cx.select(active, tile, 0.) for tile in inputs[:6])
    magnitude = op('abs', velocity)
    speeds = _weights(cx, magnitude, speed_grid)
    temperatures = _weights(cx, heat, temperature_grid)
    kp, ki = (_interpolate(cx, speeds, temperatures, table) for table in (kp_table, ki_table))
    _release(cx, magnitude, heat, *speeds, *temperatures)

    error = op('sub', command, current)
    initialized = op('ge', old, 0.)
    cx.issue('sub', old, old, kp)
    transferred = cx.select(initialized, old, 0.)
    cx.issue('mul', transferred, transferred, error)
    cx.issue('add', transferred, bias, transferred)
    requested = op('mul', kp, error)
    cx.issue('add', requested, requested, transferred)
    _release(cx, command, initialized, old, bias)
    lower = op('neg', limit)
    high, low = op('greater', requested, limit), op('greater', lower, requested)
    voltage = cx.select(high, limit, requested)
    cx.issue('copy_if', voltage, lower, low)
    saturated = op('add', high, low)
    cx.issue('mul', saturated, active, saturated)
    zero = op('fill', error, 0.)
    positive, negative = op('greater', error, zero), op('greater', zero, error)
    cx.issue('mul', high, high, positive)
    cx.issue('mul', low, low, negative)
    blocked = op('add', high, low)
    increment = op('mul', dt, ki)
    cx.issue('mul', increment, increment, error)
    cx.issue('copy_if', increment, zero, blocked)
    next_bias = op('add', transferred, increment)
    _release(cx, lower, high, low, positive, negative, blocked, increment, zero, error, transferred)
    amps = _advance(cx, current, velocity, voltage, dt, resistance, inductance, constant)
    _release(cx, current, velocity)
    torque = op('mul', constant, amps)
    outputs = [cx.select(active, value, 0.) for value in (kp, ki, requested, voltage, amps, torque)]
    for flag in (saturated, disabled):
        bits = cx.temp(*flag.shape, nl.int32)
        cx.issue('copy', bits, flag)
        outputs.append(bits)
        cx.release(flag)
    for value, previous in zip((amps, next_bias, kp), inputs[3:6], strict=True):
        outputs.append(cx.select(active, value, previous))
    _release(cx, active, kp, ki, requested, voltage, amps, torque, next_bias)
    return outputs


def _parameter(value):
    array = np.asarray(value, np.float32)
    if not np.isfinite(array).all():
        raise ValueError('expected finite parameters')
    return array


def build(m=None, G=1, *, nu, speed_grid, temperature_grid, kp_table, ki_table):
    grids = tuple(map(_parameter, (speed_grid, temperature_grid)))
    tables = tuple(map(_parameter, (kp_table, ki_table)))
    if nu < 1 or any(axis.ndim != 1 or axis.size < 2 or not (axis[1:] > axis[:-1]).all() for axis in grids):
        raise ValueError('expected actuators and strictly increasing knot vectors')
    if grids[0][0] < 0 or any(table.shape != tuple(map(len, grids)) or (table < 0).any() for table in tables):
        raise ValueError('expected nonnegative speed and speed-by-temperature gains')
    if m is not None:
        key = (__name__, G, nu, *(array.tobytes() for array in (*grids, *tables)))
        return m.cache(key, lambda: build(G=G, nu=nu, speed_grid=grids[0], temperature_grid=grids[1],
                                          kp_table=tables[0], ki_table=tables[1]))
    cx = Context(G)
    types = (np.float32,) * 11 + (np.int32,) * 2
    inputs = tuple(cx.temp(nu, 1, nl.int32 if dtype == np.int32 else nl.float32) for dtype in types)
    indices = tuple(tile.slot for tile in emit(cx, inputs, *grids, *tables))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(target, velocity, heat, current, bias, old, dt, resistance, inductance, constant, limit, rows, enabled):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (target, velocity, heat, current, bias, old, dt, resistance, inductance, constant, limit,
                   rows, enabled)
        for idx in range(len(sources)):
            nisa.dma_copy(dst=slots[idx], src=sources[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], types)


def run(target, actuator_velocity, temperature, previous, timestep, *, speed_grid, temperature_grid,
        kp_table, ki_table, resistance, inductance, torque_constant, voltage_limit,
        selected=True, enabled=True, G=1):
    target = np.asarray(target)
    if target.ndim != 2 or target.dtype != np.float32:
        raise ValueError('expected float32 (nenv, nu) target')
    nenv, nu = target.shape
    rows = np.broadcast_to(selected, (nenv,))[:, None]
    switches = np.broadcast_to(enabled, target.shape)
    if rows.dtype != bool or switches.dtype != bool:
        raise ValueError('expected boolean masks')
    if previous is None:
        previous = CurrentHistory(np.zeros_like(target), np.zeros_like(target), np.full_like(target, -1))
    data = tuple(map(np.asarray, (target, actuator_velocity, temperature, *previous)))
    active = rows & switches
    if len(data) != 6 or any(field.shape != target.shape or field.dtype != np.float32
                             or not np.isfinite(field[active]).all() for field in data):
        raise ValueError('expected matching float32 data with finite active lanes')
    old = data[5][active]
    if not ((old >= 0) | (old == -1)).all():
        raise ValueError('invalid previous kp')
    dt = _parameter(timestep)
    motor = tuple(np.broadcast_to(_parameter(value), (nu,)) for value in (
        resistance, inductance, torque_constant, voltage_limit))
    if dt.ndim or dt < 0 or (motor[0] <= 0).any() or (motor[1] < 0).any() or (motor[3] < 0).any():
        raise ValueError('invalid motor parameters or timestep')
    program = build(G=G, nu=nu, speed_grid=speed_grid, temperature_grid=temperature_grid,
                    kp_table=kp_table, ki_table=ki_table)
    values = (*data, dt, *motor, rows, switches)
    fields = {name: np.broadcast_to(value, target.shape) for name, value in zip(program.reads, values, strict=True)}
    results = [np.empty(target.shape, bool if name in ('saturated', 'disabled') else np.float32)
               for name in program.writes]
    width = 128 * G
    for batch, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **fields))):
        for dest, source in zip(results, program.simulate_batch(*args), strict=True):
            chunk = dest[batch * width:(batch + 1) * width]
            chunk[:] = source.reshape(width, nu)[:len(chunk)]
    return CurrentScheduleResult(*results[:8], CurrentHistory(*results[8:]))
