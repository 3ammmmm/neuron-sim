"""Standalone winding response and slew-limited motor outputs."""

import math
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'drive_current_slew',
    ('actuator_moment', 'qvel', 'voltage', 'previous', 'timestep', 'resistance', 'inductance',
     'torque_constant', 'voltage_limit', 'current_limit', 'rise', 'fall', 'enabled', 'reset'),
    ('actuator_velocity', 'voltage', 'current', 'actuator_force', 'qfrc_actuator',
     'electrical_power', 'copper_loss', 'history'),
)


def _clip(cx, value, lower, upper):
    for left, right, bound in ((lower, value, lower), (value, upper, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', value, bound, outside)
        cx.release(outside)


def _decay(cx, exponent):
    """Consume x <= 0; evaluate exp and expm1 on the same reduced interval [-1, 0]."""
    underflow = cx.binary('le', exponent, -104.)
    factor = cx.binary('fill', exponent, 1.)
    zero = cx.binary('fill', exponent, 0.)
    cx.issue('copy_if', exponent, zero, underflow)
    cx.issue('copy_if', factor, zero, underflow)
    cx.release(zero)
    cx.release(underflow)
    for step in (64, 32, 16, 8, 4, 2, 1):
        take = cx.binary('le', exponent, -float(step))
        reduced = cx.binary('offset', exponent, float(step))
        cx.issue('copy_if', exponent, reduced, take)
        cx.issue('scale', reduced, factor, math.exp(-step))
        cx.issue('copy_if', factor, reduced, take)
        cx.release(reduced)
        cx.release(take)
    series = cx.binary('scale', exponent, 1 / math.factorial(11))
    for degree in range(10, 0, -1):
        cx.issue('offset', series, series, 1 / math.factorial(degree))
        cx.issue('mul', series, series, exponent)
    cx.release(exponent)
    decay = cx.binary('offset', series, 1.)
    cx.issue('mul', decay, decay, factor)
    reduced = cx.binary('lt', factor, 1.)
    cx.release(factor)
    weight = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', series, weight, reduced)
    cx.release(weight)
    cx.release(reduced)
    return decay, series


def _response(cx, old, equilibrium, dt, resistance, inductance):
    algebraic = cx.binary('le', inductance, 0.)
    safe = cx.select(algebraic, resistance, inductance)
    product = cx.binary('mul', dt, resistance)
    exponent = prim_recip.emit_div(cx, product, safe)
    cx.release(product)
    cx.release(safe)
    cx.issue('neg', exponent, exponent)
    decay, weight = _decay(cx, exponent)
    cx.issue('mul', decay, decay, old)
    cx.issue('mul', weight, weight, equilibrium)
    cx.issue('sub', decay, decay, weight)
    cx.release(weight)
    cx.issue('copy_if', decay, equilibrium, algebraic)
    cx.release(algebraic)
    return decay


def emit(cx, moment, qvel, voltage, previous, dt, resistance, inductance, gain, vmax, imax,
         rise, fall, enabled, reset):
    """Borrow resident inputs and return owned tiles in binding order."""
    nu, nv = moment.shape
    active = cx.binary('fill', previous, 1.)
    zero = cx.binary('fill', previous, 0.)
    cx.issue('copy_if', active, zero, reset)
    cx.release(zero)
    advance = cx.select(enabled, active, 0.)
    cx.release(active)
    transmission = cx.temp(nu, nv)
    cx.issue('fill', transmission, transmission, 0.)
    for axis in range(nv):
        cx.issue('copy_if', transmission.cols(axis), moment.cols(axis), advance)
    terms = cx.binary('mul_rows', transmission, qvel)
    speed = cx.temp(nu, 1)
    cx.issue('sum_cols', speed, terms)
    cx.release(terms)
    applied = cx.select(advance, voltage, 0.)
    old = cx.select(advance, previous, 0.)
    cx.release(advance)
    negative = cx.binary('neg', vmax)
    _clip(cx, applied, negative, vmax)
    cx.release(negative)
    net = cx.binary('mul', gain, speed)
    cx.issue('sub', net, applied, net)
    equilibrium = prim_recip.emit_div(cx, net, resistance)
    cx.release(net)
    current = _response(cx, old, equilibrium, dt, resistance, inductance)
    cx.release(equilibrium)
    low = cx.binary('mul', fall, dt)
    high = cx.binary('mul', rise, dt)
    cx.issue('sub', low, old, low)
    cx.issue('add', high, old, high)
    cx.release(old)
    negative = cx.binary('neg', imax)
    for left, right, dst, bound in ((negative, low, low, negative), (high, imax, high, imax)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', dst, bound, outside)
        cx.release(outside)
    _clip(cx, current, low, high)
    for tile in (negative, low, high):
        cx.release(tile)
    history = cx.select(enabled, current, previous)
    force = cx.binary('mul', gain, current)
    for axis in range(nv):
        column = transmission.cols(axis)
        cx.issue('mul', column, column, force)
    load = cx.binary('copy', transmission.rows(0, 1))
    for motor in range(1, nu):
        cx.issue('add', load, load, transmission.rows(motor, 1))
    cx.release(transmission)
    power = cx.binary('mul', applied, current)
    loss = cx.binary('mul', current, current)
    cx.issue('mul', loss, loss, resistance)
    return speed, applied, current, force, load, power, loss, history


def build(nu, nv, G=1):
    if nu < 1 or nv < 1:
        raise ValueError('expected positive motor and velocity counts')
    cx = _conv.Context(G)
    inputs = [cx.temp(nu, nv), cx.temp(1, nv)]
    inputs.extend(cx.temp(nu, 1) for _ in BINDING.reads[2:-2])
    inputs.extend(cx.temp(nu, 1, nl.int32) for _ in range(2))
    ports = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(ports)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(moment, qvel, voltage, previous, dt, resistance, inductance, gain, vmax, imax, rise, fall,
               enabled, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        fields = (moment, qvel, voltage, previous, dt, resistance, inductance, gain, vmax, imax, rise, fall,
                  enabled, reset)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[port], nl.float32, buffer=nl.shared_hbm) for port in ports]
        for index, port in enumerate(ports):
            nisa.dma_copy(dst=outputs[index], src=slots[port])
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * (len(inputs) - 2) + (np.int32,) * 2)


def batches(program, actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
            torque_constant, voltage_limit, current_limit, rise, fall, *, enabled=True, reset=False):
    """Broadcast the standalone motor inputs and pad physical batches using environment zero."""
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    fields = (actuator_moment, qvel, voltage, previous)
    params = (resistance, inductance, torque_constant, voltage_limit, current_limit)
    if any(field.dtype != np.float32 for field in (*fields, *params)):
        raise TypeError('expected float32 motor inputs')
    if (program.shapes[0][2:] != (nu, nv) or qvel.shape != (nenv, nv) or previous.shape != shape
            or voltage.shape != shape or any(param.shape != (nu,) for param in params) or np.ndim(timestep)):
        raise ValueError('inconsistent motor input shapes')
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if reset.dtype != np.bool_ or np.asarray(enabled).dtype != np.bool_:
        raise TypeError('expected boolean enabled and reset')
    values = (timestep, *params, rise, fall, enabled, reset)
    arrays = (*fields, *(np.broadcast_to(value, shape) for value in values))
    return program.batches(SimpleNamespace(nenv=nenv, **dict(zip(program.reads, arrays, strict=True))))
