"""One thermal step on resident actuator tiles; temperature is the recurrent state."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip, prim_trig
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_thermal',
                  ('temperature', 'candidate_force', 'dt', 'base_lower', 'base_upper', 'ambient', 'capacity',
                   'conductance', 'loss_coeff', 'onset', 'cutoff', 'selected', 'enabled', 'reset'),
                  ('lower', 'upper', 'actuator_force', 'loss_power', 'heat', 'derated', 'temperature'))
_Data = make_data_class(BINDING.reads + BINDING.writes[:-1])


class ThermalSpec(NamedTuple):
    nu: int


def bind(temperature, candidate_force, dt, lower, upper, ambient, capacity, conductance, loss_coeff,
         onset, cutoff, *, selected=True, enabled=True, reset=False):
    """Validate inputs and broadcast runtime fields without evaluating the step."""
    state, command = np.asarray(temperature), np.asarray(candidate_force)
    shape = state.shape
    if state.ndim != 2 or command.shape != shape or state.dtype != np.float32 or command.dtype != np.float32:
        raise ValueError('expected matching float32 (nenv, nu) arrays')

    def mask(value, row=False):
        value = np.asarray(value)
        if value.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        if row:
            value = np.broadcast_to(value, shape[:1])[:, None]
        return np.broadcast_to(value, shape)

    selected, enabled, reset = mask(selected, True), mask(enabled), mask(reset, True)
    advancing = selected & enabled & ~reset
    if not np.isfinite(state[advancing]).all() or not np.isfinite(command[advancing]).all():
        raise ValueError('nonfinite state or command on advancing slots')
    dt = np.asarray(dt, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    params = tuple(np.broadcast_to(np.asarray(value, np.float32), shape) for value in
                   (dt, lower, upper, ambient, capacity, conductance, loss_coeff, onset, cutoff))
    _, lower, upper, _, capacity, conductance, loss_coeff, onset, cutoff = params
    invalid = (lower > 0) | (upper < 0) | (capacity <= 0) | (conductance < 0) | (loss_coeff < 0) | (onset >= cutoff)
    if not all(np.isfinite(value).all() for value in params) or invalid.any():
        raise ValueError('invalid thermal parameters')
    outputs = [np.empty_like(state) for _ in range(5)]
    return ThermalSpec(shape[1]), _Data(shape[0], np.float32, state, command, *params, selected, enabled, reset,
                                        *outputs, np.empty(shape, bool))


def _gain(cx, dt, capacity, conductance):
    """Integrate constant power, avoiding cancellation in (1-exp(-x))/x near zero."""
    rate = prim_recip.emit_div(cx, dt, capacity)
    decay = cx.binary('mul', rate, conductance)
    small = cx.binary('le', decay, .5)
    argument = cx.binary('neg', decay)
    cx.release(decay)
    exponential = prim_trig.emit_exp(cx, argument)
    one = cx.binary('fill', rate, 1.)
    cx.issue('sub', exponential, one, exponential)
    divisor = cx.select(small, one, conductance)
    cx.release(one)
    gain = prim_recip.emit_div(cx, exponential, divisor)
    cx.release(divisor)
    cx.release(exponential)
    term = cx.select(small, argument, 0.)
    cx.release(argument)
    series = cx.binary('fill', rate, 1 / 40320)
    for factorial in (5040, 720, 120, 24, 6, 2, 1):
        cx.issue('mul', series, series, term)
        cx.issue('offset', series, series, 1 / factorial)
    cx.issue('mul', series, series, rate)
    cx.issue('copy_if', gain, series, small)
    for tile in (series, term, small, rate):
        cx.release(tile)
    return gain


def emit(cx, model, constants=()):
    fields = cx.fields
    state, ambient, command = fields['temperature'], fields['ambient'], fields['candidate_force']
    active, enabled, reset = (cx.binary('copy', fields[name]) for name in ('selected', 'enabled', 'reset'))
    cx.issue('mul', active, active, enabled)
    cx.release(enabled)
    advance = cx.binary('greater', active, reset)
    cx.release(reset)
    start = cx.select(advance, state, ambient)
    force = cx.select(advance, command, 0.)
    high_temp = cx.binary('greater', start, fields['onset'])
    cx.issue('mul', fields['derated'], high_temp, advance)
    span = cx.binary('sub', fields['cutoff'], fields['onset'])
    margin = cx.binary('sub', fields['cutoff'], start)
    fraction = prim_recip.emit_div(cx, margin, span)
    cx.release(span)
    cx.release(margin)
    full = cx.binary('ge', fraction, 1.)
    partial = cx.binary('greater', high_temp, full)
    cx.release(full)
    cx.release(high_temp)
    scale = cx.select(partial, fraction, 1.)
    cx.release(partial)
    cx.release(fraction)
    below = cx.binary('greater', fields['cutoff'], start)
    limited = cx.select(below, scale, 0.)
    cx.release(scale)
    cx.release(below)
    for name, infinity in (('lower', -float('inf')), ('upper', float('inf'))):
        scaled = cx.binary('mul', fields['base_' + name], limited)
        bound = cx.select(advance, scaled, 0.)
        cx.release(scaled)
        cx.issue('fill', fields[name], fields[name], infinity)
        cx.issue('copy_if', fields[name], bound, active)
        inside = cx.binary('greater', force, bound) if name == 'lower' else cx.binary('greater', bound, force)
        cx.issue('copy_if', bound, force, inside)
        cx.release(inside)
        cx.release(force)
        force = bound
    cx.release(limited)
    cx.issue('copy', fields['actuator_force'], command)
    cx.issue('copy_if', fields['actuator_force'], force, active)
    power = fields['loss_power']
    cx.issue('mul', power, force, force)
    cx.release(force)
    cx.issue('mul', power, power, fields['loss_coeff'])
    cx.issue('mul', fields['heat'], power, fields['dt'])
    conductance = fields['conductance']
    gain = _gain(cx, fields['dt'], fields['capacity'], conductance)
    delta = cx.binary('sub', start, ambient)
    cx.issue('mul', delta, conductance, delta)
    cx.issue('sub', delta, power, delta)
    cx.issue('mul', delta, gain, delta)
    cx.issue('add', delta, start, delta)
    updated = cx.select(active, ambient, state)
    cx.issue('copy_if', updated, delta, advance)
    fields['temperature'] = updated
    for tile in (active, advance, start, gain, delta):
        cx.release(tile)


def build(m, G=1) -> _conv.Kernel:
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: build(ThermalSpec(m.nu), G))
    if m.nu < 1:
        raise ValueError('expected a nonempty actuator axis')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes[:-1]:
        integer = name in ('selected', 'enabled', 'reset', 'derated')
        cx.fields[name] = cx.temp(1, m.nu, nl.int32 if integer else nl.float32)
    cx.instructions['DMA'] = len(BINDING.reads) + len(BINDING.writes)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)

    @nki.jit
    def kernel(temperature, candidate_force, dt, base_lower, base_upper, ambient, capacity, conductance,
               loss_coeff, onset, cutoff, selected, enabled, reset):
        inputs = (temperature, candidate_force, dt, base_lower, base_upper, ambient, capacity, conductance,
                  loss_coeff, onset, cutoff, selected, enabled, reset)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm) for slot in writes]
        for index in range(len(writes)):
            nisa.dma_copy(dst=outputs[index], src=slots[writes[index]])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], outputs[5], outputs[6]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,) * 3)
