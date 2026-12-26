"""Edge-aligned PWM: packed interval coefficients and a serial winding history."""

from dataclasses import dataclass, field
from math import isfinite

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

MAX_INTERVALS = 16
BINDING = Binding('motor_switch_cycle',
                  ('actuator_moment', 'qvel', 'voltage', 'previous', 'timestep', 'resistance', 'inductance',
                   'torque_constant', 'period', 'phase', 'duty'),
                  ('actuator_velocity', 'current', 'phase', 'actuator_force', 'qfrc_actuator', 'electrical_work',
                   'copper_loss', 'intervals', 'over_budget'))
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)


@dataclass(frozen=True)
class MotorSpec:
    nu: int
    nv: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
         torque_constant, period, phase, duty):
    """Expose runtime operands as environment views, without preparing any edges."""
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, nu)
    controls = voltage, previous, period, phase, duty
    params = resistance, inductance, torque_constant
    if qvel.shape != (nenv, nv) or any(item.shape != shape for item in controls):
        raise ValueError('invalid motor state shapes')
    if any(item.shape != (nu,) for item in params):
        raise ValueError('invalid motor parameter shapes')
    for item in (actuator_moment, qvel, *controls, *params):
        if item.dtype != np.float32 or not all(map(isfinite, item.flat)):
            raise ValueError('expected finite float32 arrays')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not isfinite(step) or step <= 0 or min(resistance) <= 0 or min(inductance) < 0:
        raise ValueError('invalid step or winding parameters')
    for position, length, fraction in zip(phase.flat, period.flat, duty.flat, strict=True):
        if not 0 <= position < length or not 0 <= fraction <= 1:
            raise ValueError('invalid phase or duty')
    views = (np.broadcast_to(item, shape) for item in (step, *params))
    return _Data(nenv, np.float32, actuator_moment, qvel, voltage, previous, *views, period, phase, duty,
                 np.empty_like(phase), np.empty_like(phase), np.empty_like(phase), np.empty_like(qvel),
                 np.empty_like(phase), np.empty_like(phase), np.empty(shape, np.int32), np.empty(shape, bool))


def _edges(cx, nu):
    fields = cx.fields
    period, phase, step = fields['period'], fields['phase'], fields['timestep']
    edge = cx.binary('mul', period, fields['duty'])
    on = cx.binary('greater', edge, phase)
    partial = cx.binary('greater', period, edge)
    start = cx.binary('neg', phase)
    elapsed = cx.binary('fill', step, 0.)
    enabled = cx.binary('greater', edge, elapsed)
    cycles = cx.binary('fill', step, 0.)
    count = cx.binary('fill', step, 0.)
    durations = cx.temp(MAX_INTERVALS * nu, 1)
    applied = cx.temp(MAX_INTERVALS * nu, 1)
    for index in range(MAX_INTERVALS):
        pulse = cx.binary('mul', on, partial)
        wrap = cx.binary('le', pulse, 0.)
        boundary = cx.binary('offset', cycles, 1.)
        cx.issue('mul', boundary, boundary, period)
        cx.issue('sub', boundary, boundary, phase)
        falling = cx.binary('add', start, edge)
        cx.issue('copy_if', boundary, falling, pulse)
        active = cx.binary('greater', step, elapsed)
        beyond = cx.binary('greater', boundary, step)
        reached = cx.binary('le', beyond, 0.)
        cx.issue('mul', reached, reached, active)
        end = cx.select(reached, boundary, step)
        cx.issue('sub', durations.rows(index * nu, nu), end, elapsed)
        positive = cx.binary('greater', end, elapsed)
        cx.issue('add', count, count, positive)
        cx.issue('mul', applied.rows(index * nu, nu), on, fields['voltage'])
        cx.issue('mul', reached, reached, wrap)
        cx.issue('add', cycles, cycles, reached)
        cx.issue('copy_if', start, boundary, reached)
        cx.issue('mul', on, wrap, enabled)
        for tile in (pulse, wrap, boundary, falling, active, beyond, reached, positive, elapsed):
            cx.release(tile)
        elapsed = end
    over = cx.binary('greater', step, elapsed)
    cx.issue('copy', fields['over_budget'], over)
    cx.issue('copy', fields['intervals'], count)
    remainder = cx.binary('sub', step, start)
    reduced = cx.binary('sub', remainder, period)
    below = cx.binary('greater', period, remainder)
    cx.issue('copy_if', reduced, remainder, below)
    cx.issue('copy_if', reduced, phase, over)
    fields['phase'] = reduced
    for tile in (edge, on, partial, enabled, start, elapsed, cycles, count, remainder, below):
        cx.release(tile)
    return durations, applied, over


def _coefficients(cx, exponent, static):
    """Compute rise and mean gain without subtracting nearly equal exponentials."""
    negative = cx.binary('neg', exponent)
    decay = emit_exp(cx, negative)
    cx.release(negative)
    one = cx.binary('fill', exponent, 1.)
    small = cx.binary('lt', exponent, 0.5)
    safe = cx.select(small, one, exponent)
    rise = cx.binary('sub', one, decay)
    weight = emit_div(cx, rise, safe)
    cx.release(safe)
    gain = cx.binary('sub', one, weight)
    local = cx.select(small, exponent, 0.)
    series = cx.binary('copy', local)
    for divisor in range(10, 2, -1):
        cx.issue('scale', series, series, 1. / divisor)
        cx.issue('sub', series, one, series)
        cx.issue('mul', series, series, local)
    cx.issue('scale', series, series, 0.5)
    cx.issue('copy_if', gain, series, small)
    cx.issue('sub', series, one, series)
    cx.issue('copy_if', weight, series, small)
    cx.issue('mul', series, series, local)
    cx.issue('copy_if', rise, series, small)
    cx.issue('sub', series, one, series)
    cx.issue('copy_if', decay, series, small)
    zero = cx.binary('fill', one, 0.)
    for tile, value in ((gain, one), (weight, zero), (rise, one), (decay, zero)):
        cx.issue('copy_if', tile, value, static)
    for tile in (one, zero, local, small, series):
        cx.release(tile)
    return decay, rise, weight, gain


def _integrate(cx, nu, durations, applied, emf):
    fields = cx.fields
    indices = tuple(range(nu)) * MAX_INTERVALS
    resistance = _conv.gather_static(cx, fields['resistance'], indices)
    inductance = _conv.gather_static(cx, fields['inductance'], indices)
    static = cx.binary('le', inductance, 0.)
    one = cx.binary('fill', inductance, 1.)
    cx.issue('copy_if', inductance, one, static)
    cx.release(one)
    scaled = cx.binary('mul', durations, resistance)
    exponent = emit_div(cx, scaled, inductance)
    cx.release(inductance)
    cx.release(scaled)
    decay, rise, weight, gain = _coefficients(cx, exponent, static)
    cx.release(exponent)
    cx.release(static)
    drive = _conv.gather_static(cx, emf, indices)
    cx.issue('sub', drive, applied, drive)
    steady = emit_div(cx, drive, resistance)
    cx.release(drive)
    history = cx.temp(*steady.shape)
    current = fields['current']
    cx.issue('copy', current, fields['previous'])
    injection = cx.binary('mul', steady, rise)
    for offset in range(0, nu * MAX_INTERVALS, nu):
        cx.issue('copy', history.rows(offset, nu), current)
        final = cx.binary('mul', current, decay.rows(offset, nu))
        cx.issue('add', final, final, injection.rows(offset, nu))
        idle = cx.binary('le', durations.rows(offset, nu), 0.)
        cx.issue('copy_if', final, current, idle)
        cx.issue('copy', current, final)
        cx.release(final)
        cx.release(idle)
    cx.release(injection)
    cx.release(decay)
    mean = cx.binary('mul', history, weight)
    diff = cx.binary('sub', history, steady)
    cx.issue('mul', steady, steady, gain)
    cx.issue('add', mean, mean, steady)
    cx.issue('scale', rise, rise, 0.5)
    cx.issue('sub', gain, gain, rise)
    cx.issue('mul', diff, diff, diff)
    cx.issue('mul', diff, diff, weight)
    cx.issue('mul', diff, diff, gain)
    square = cx.binary('mul', mean, mean)
    cx.issue('add', square, square, diff)
    cx.issue('mul', square, square, durations)
    cx.issue('mul', square, square, resistance)
    cx.issue('mul', mean, mean, durations)
    cx.issue('mul', applied, applied, mean)
    for name, source in (('actuator_force', mean), ('electrical_work', applied), ('copper_loss', square)):
        target = fields[name]
        cx.issue('fill', target, target, 0.)
        for offset in range(0, nu * MAX_INTERVALS, nu):
            cx.issue('add', target, target, source.rows(offset, nu))
    for tile in (resistance, history, weight, rise, gain, steady, diff, square, mean):
        cx.release(tile)


def emit(cx, model):
    fields = cx.fields
    moment = fields['actuator_moment']
    products = cx.binary('mul_rows', moment, fields['qvel'])
    cx.issue('sum_cols', fields['actuator_velocity'], products)
    cx.release(products)
    emf = cx.binary('mul', fields['actuator_velocity'], fields['torque_constant'])
    durations, applied, over = _edges(cx, model.nu)
    _integrate(cx, model.nu, durations, applied, emf)
    force = fields['actuator_force']
    cx.issue('mul', force, force, fields['torque_constant'])
    average = emit_div(cx, force, fields['timestep'])
    cx.issue('copy', force, average)
    cx.issue('copy_if', fields['current'], fields['previous'], over)
    zero = cx.binary('fill', force, 0.)
    for name in ('actuator_force', 'electrical_work', 'copper_loss'):
        cx.issue('copy_if', fields[name], zero, over)
    load = fields['qfrc_actuator']
    cx.issue('fill', load, load, 0.)
    for axis in range(model.nv):
        term = cx.binary('mul', moment.cols(axis), force)
        for motor in range(model.nu):
            cx.issue('add', load.cols(axis), load.cols(axis), term.rows(motor, 1))
        cx.release(term)
    for tile in (emf, durations, applied, over, average, zero):
        cx.release(tile)


def build(m: MotorSpec, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    sizes = dict(actuator_moment=(model.nu, model.nv), qvel=(1, model.nv), qfrc_actuator=(1, model.nv))
    for name in _FIELDS:
        dtype = nl.int32 if name in ('intervals', 'over_budget') else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (model.nu, 1)), dtype)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
               torque_constant, period, phase, duty):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
                  torque_constant, period, phase, duty)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])
