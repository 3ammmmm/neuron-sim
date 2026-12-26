"""Runtime-limited PI controller and winding update on resident motor tiles."""

from math import factorial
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


class CurrentLoopResult(NamedTuple):
    unlimited_voltage: np.ndarray
    voltage: np.ndarray
    saturated: np.ndarray
    current: np.ndarray
    next_integral: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


BINDING = Binding('actuator_current_loop', (
    'actuator_moment', 'qvel', 'target_current', 'current', 'integral', 'timestep', 'resistance', 'inductance',
    'torque_constant', 'voltage_limit', 'current_limit', 'bus_voltage', 'kp', 'ki', 'backcalc', 'enabled',
), CurrentLoopResult._fields)


def _clip(cx, value, limit):
    upper = cx.binary('greater', value, limit)
    result = cx.select(upper, limit, value)
    lower = cx.binary('neg', limit)
    cx.issue('greater', upper, lower, value)
    cx.issue('copy_if', result, lower, upper)
    _release(cx, upper, lower)
    return result


def _winding(cx, previous, drive, dt, resistance, inductance):
    zero = cx.binary('fill', inductance, 0.)
    dynamic = cx.binary('greater', inductance, zero)
    safe = cx.select(dynamic, inductance, 1.)
    numerator = cx.binary('mul', dt, resistance)
    exponent = emit_div(cx, numerator, safe)
    _release(cx, numerator, safe)
    cx.issue('neg', exponent, exponent)
    decay = emit_exp(cx, exponent)
    small = cx.binary('ge', exponent, -0.5)
    arg = cx.select(small, exponent, zero)
    _release(cx, zero, exponent)
    series = cx.binary('fill', arg, 1 / factorial(9))
    for degree in range(8, 0, -1):
        cx.issue('mul', series, series, arg)
        cx.issue('offset', series, series, 1 / factorial(degree))
    cx.issue('mul', series, series, arg)
    expm1 = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', expm1, series, small)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    _release(cx, series, arg, small)
    steady = emit_div(cx, drive, resistance)
    cx.issue('mul', decay, decay, previous)
    cx.issue('mul', expm1, expm1, steady)
    cx.issue('sub', decay, decay, expm1)
    cx.issue('copy_if', steady, decay, dynamic)
    _release(cx, decay, expm1, dynamic)
    return steady


def emit(cx, actuator_moment, qvel, target_current, current, integral, timestep, resistance, inductance,
         torque_constant, voltage_limit, current_limit, bus_voltage, kp, ki, backcalc, enabled):
    """Borrow the input tiles and leave seven result tiles live in binding order."""
    nu, nv = actuator_moment.shape
    mask = cx.binary('copy', enabled)
    moment = cx.binary('fill', actuator_moment, 0.)
    for axis in range(nv):
        cx.issue('copy_if', moment.cols(axis), actuator_moment.cols(axis), mask)
    products = cx.binary('mul_rows', moment, qvel)
    emf = cx.temp(nu, 1)
    cx.issue('sum_cols', emf, products)
    cx.issue('mul', emf, emf, torque_constant)
    cx.release(products)
    previous = cx.select(mask, current, 0.)
    error = cx.select(mask, target_current, 0.)
    cx.issue('sub', error, error, previous)
    zero = cx.binary('fill', ki, 0.)
    advance = cx.binary('greater', ki, zero)
    cx.issue('mul', advance, advance, mask)
    bias = cx.select(advance, integral, 0.)
    request = cx.binary('mul', kp, error)
    cx.issue('add', request, emf, request)
    cx.issue('add', request, request, bias)
    bus_lower = cx.binary('greater', voltage_limit, bus_voltage)
    limit = cx.select(bus_lower, bus_voltage, voltage_limit)
    voltage = _clip(cx, request, limit)
    _release(cx, limit, bus_lower)
    residual = cx.binary('sub', voltage, request)
    magnitude = cx.binary('abs', residual)
    saturated = cx.temp(nu, 1, nl.int32)
    cx.issue('greater', saturated, magnitude, zero)
    _release(cx, magnitude, zero)
    cx.issue('mul', residual, residual, backcalc)
    cx.issue('mul', error, error, ki)
    cx.issue('add', error, error, residual)
    cx.issue('mul', error, error, timestep)
    cx.issue('add', bias, bias, error)
    updated = cx.select(advance, bias, integral)
    _release(cx, residual, error, bias, advance)
    drive = cx.binary('sub', voltage, emf)
    amps = _winding(cx, previous, drive, timestep, resistance, inductance)
    _release(cx, previous, drive, emf)
    clipped = _clip(cx, amps, current_limit)
    cx.release(amps)
    history = cx.select(mask, clipped, current)
    force = cx.binary('mul', clipped, torque_constant)
    _release(cx, mask, clipped)
    terms = cx.temp(nu, nv)
    for axis in range(nv):
        cx.issue('mul', terms.cols(axis), moment.cols(axis), force)
    cx.release(moment)
    load = cx.binary('copy', terms.rows(0, 1))
    for motor in range(1, nu):
        cx.issue('add', load, load, terms.rows(motor, 1))
    cx.release(terms)
    return request, voltage, saturated, history, updated, force, load


def build(m=None, G=1, *, nu=1, nv=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if min(nu, nv) < 1:
        raise ValueError('expected positive motor and velocity dimensions')
    cx = Context(G)
    inputs = [cx.temp(nu, nv), cx.temp(1, nv)]
    inputs.extend(cx.temp(nu, 1) for name in BINDING.reads[2:-1])
    inputs.append(cx.temp(nu, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(moment, velocity, target, current, integral, dt, resistance, inductance, constant, voltage_limit,
               current_limit, bus, kp, ki, backcalc, enabled):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (moment, velocity, target, current, integral, dt, resistance, inductance, constant, voltage_limit,
                  current_limit, bus, kp, ki, backcalc, enabled)
        for idx in range(len(fields)):
            nisa.dma_copy(dst=slots[idx], src=fields[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], (np.float32,) * (len(inputs) - 1) + (np.int32,))


def run(actuator_moment, qvel, target_current, current, integral, timestep, resistance, inductance,
        torque_constant, voltage_limit, current_limit, bus_voltage, kp, ki, backcalc, enabled=True, *, G=1):
    """Simulate one step; feed current and next_integral back independently."""
    nenv, nu, nv = actuator_moment.shape
    shape = nenv, nu
    params = resistance, inductance, torque_constant, voltage_limit, current_limit
    if qvel.shape != (nenv, nv) or any(value.shape != shape for value in (current, integral, target_current)):
        raise ValueError('inconsistent velocity or motor state shape')
    if any(value.dtype != np.float32 for value in (actuator_moment, qvel, target_current, current, integral, *params)):
        raise ValueError('expected float32 arrays')
    if any(value.shape != (nu,) or not np.isfinite(value).all() for value in params):
        raise ValueError('expected finite motor vectors')
    nonnegative = inductance, voltage_limit, current_limit
    if not (resistance > 0).all() or not all((value >= 0).all() for value in nonnegative):
        raise ValueError('invalid motor parameters')
    enabled = np.broadcast_to(enabled, shape)
    dt = np.asarray(timestep, np.float32)
    if enabled.dtype != np.bool_ or dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected boolean enabled and a finite nonnegative scalar timestep')
    if not np.isfinite(qvel).all() or not np.isfinite(actuator_moment[enabled]).all():
        raise ValueError('expected finite velocities and active transmission rows')
    controls = tuple(np.asarray(value, np.float32) for value in (bus_voltage, kp, ki, backcalc))
    if not all(np.isfinite(value).all() and (value >= 0).all() for value in controls):
        raise ValueError('expected finite nonnegative bus voltage and gains')
    values = (actuator_moment, qvel, target_current, current, integral, dt, *params, *controls, enabled)
    data = SimpleNamespace(nenv=nenv)
    for name, value in zip(BINDING.reads, values, strict=True):
        setattr(data, name, value if name in ('actuator_moment', 'qvel') else np.broadcast_to(value, shape))
    kernel = build(G=G, nu=nu, nv=nv)
    outputs = CurrentLoopResult(*(np.empty(qvel.shape if name == 'qfrc_actuator' else shape,
                                          bool if name == 'saturated' else np.float32) for name in BINDING.writes))
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        for result, tile in zip(outputs, kernel.simulate_batch(*args), strict=True):
            chunk = result[batch * width:(batch + 1) * width]
            chunk[:] = tile.reshape(width, -1)[:len(chunk)]
    if not np.isfinite(outputs.unlimited_voltage).all():
        raise ValueError('nonfinite voltage request')
    return outputs
