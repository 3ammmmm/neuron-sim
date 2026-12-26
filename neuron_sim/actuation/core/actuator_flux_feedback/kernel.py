"""Batched winding feedback with independent current and irreversible flux state."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('actuator_flux_feedback',
                  ('actuator_moment', 'qvel', 'voltage', 'previous', 'temperature', 'retention', 'motor', 'valid'),
                  ('retention', 'flux', 'actuator_velocity', 'back_emf', 'voltage', 'current', 'actuator_force',
                   'qfrc_actuator', 'shaft_power', 'copper_loss', 'history', 'bad'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
FluxFeedbackResult = namedtuple('FluxFeedbackResult', BINDING.writes[:-1])


def bind(actuator_moment, qvel, voltage, previous, temperature, retention, timestep, *,
         resistance, inductance, voltage_limit, current_limit, nominal_flux, flux_range,
         reference_temperature, temperature_coeff, demag_onset, demag_coeff, valid=None):
    """Pack runtime inputs. Rejected environments hold both states and report bad."""
    nenv, nu, nv = actuator_moment.shape
    states = voltage, previous, temperature, retention
    params = (resistance, inductance, voltage_limit, current_limit, nominal_flux,
              reference_temperature, temperature_coeff, demag_onset, demag_coeff)
    if not nu or not nv or qvel.shape != (nenv, nv) or any(state.shape != (nenv, nu) for state in states):
        raise ValueError('expected nonempty motor and velocity axes and matching environment states')
    if any(field.dtype != np.float32 for field in (actuator_moment, qvel, *states, *params, flux_range)):
        raise TypeError('expected float32 arrays')
    if flux_range.shape != (nu, 2) or any(param.shape != (nu,) for param in params):
        raise ValueError('expected (nu, 2) flux bounds and (nu,) motor parameters')
    step = np.asarray(timestep, np.float32)
    if (step.ndim or not np.isfinite(step) or step < 0 or
            not all(np.isfinite(param).all() for param in (*params, flux_range))):
        raise ValueError('expected finite parameters and nonnegative scalar step')
    lower, upper = flux_range.T
    nonnegative = inductance, voltage_limit, current_limit, nominal_flux, lower, demag_coeff
    if (resistance <= 0).any() or (upper < lower).any() or any((param < 0).any() for param in nonnegative):
        raise ValueError('invalid motor parameters')
    if valid is None:
        valid = np.ones(nenv, bool)
    if valid.shape != (nenv,) or valid.dtype != bool:
        raise ValueError('expected a boolean per environment')
    motor = np.stack((*params, lower, upper, np.broadcast_to(step, (nu,))), axis=1)
    fields = dict(zip(BINDING.reads, (actuator_moment, qvel, *states, np.broadcast_to(motor, (nenv, nu, 12)), valid),
                      strict=True))
    for name in BINDING.writes[:-1]:
        if name not in fields:
            fields[name] = np.empty_like(qvel if name == 'qfrc_actuator' else voltage)
    fields['bad'] = np.empty(nenv, bool)
    return Model(Option(), dict(nu=nu, nv=nv), {}, {}, np.float32), _Data(nenv, np.float32, **fields)


def run(*args, **kwargs):
    """Reference-compatible float32 entry; use bind/run_segment for per-row rejection flags."""
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    if result.bad.any():
        raise ValueError('invalid environment in flux feedback')
    return FluxFeedbackResult(*(getattr(result, name) for name in FluxFeedbackResult._fields))


def _clip(cx, value, lower, upper):
    result = cx.select(cx.binary('greater', lower, value), lower, value)
    cx.issue('copy_if', result, upper, cx.binary('greater', result, upper))
    return result


def _decay(cx, exponent):
    decay = emit_exp(cx, exponent)
    small = cx.binary('ge', exponent, -0.25)
    argument = cx.select(small, exponent, 0.)
    series = cx.binary('scale', argument, 1 / 720)
    for coefficient in (1 / 120, 1 / 24, 1 / 6, 0.5, 1.):
        cx.issue('offset', series, series, coefficient)
        cx.issue('mul', series, series, argument)
    delta = cx.binary('offset', decay, -1.)
    cx.issue('copy_if', delta, series, small)
    return decay, delta


def _guard(cx, fields, nu):
    valid = cx.binary('copy', fields['valid'])
    clean = []
    motors = cx.binary('fill', fields['retention'], 1.)
    for name in BINDING.reads[:6]:
        value = fields[name]
        bits = cx.binary('mask_bits', value, 0x7fffffff)
        finite = cx.binary('lt', bits, float('inf'))
        cx.release(bits)
        if name == 'retention':
            for op, bound in (('ge', 0.), ('le', 1.)):
                cx.issue('mul', finite, finite, cx.binary(op, value, bound))
        clean.append(cx.select(finite, value, 0.))
        if value.shape[1] > 1:
            rows = cx.temp(value.shape[0], 1)
            cx.issue('min_cols', rows, finite)
            cx.release(finite)
            finite = rows
        target = valid if name == 'qvel' else motors
        cx.issue('mul', target, target, finite)
        cx.release(finite)
    for row in range(nu):
        cx.issue('mul', valid, valid, motors.rows(row, 1))
    for row in range(nu):
        cx.issue('copy', motors.rows(row, 1), valid)
    return valid, motors, clean


def emit(cx, model):
    fields = cx.fields
    valid, enabled, clean = _guard(cx, fields, model.nu)
    moment, qvel, voltage, previous, temperature, retention = clean
    (resistance, inductance, vmax, imax, nominal, reference, coeff, onset, damage, lower, upper, step) = (
        fields['motor'].cols(index) for index in range(12))
    zero = cx.binary('fill', retention, 0.)
    excess = cx.binary('sub', temperature, onset)
    cx.issue('copy_if', excess, zero, cx.binary('lt', excess, 0.))
    remaining = cx.binary('sub', cx.binary('fill', zero, 1.), cx.binary('mul', excess, damage))
    retained = _clip(cx, remaining, zero, retention)
    factor = cx.binary('mul', coeff, cx.binary('sub', temperature, reference))
    cx.issue('offset', factor, factor, 1.)
    raw = cx.binary('mul', cx.binary('mul', nominal, retained), factor)
    flux = cx.select(enabled, _clip(cx, raw, lower, upper), 0.)
    retained = cx.select(enabled, retained, fields['retention'])
    products = cx.temp(model.nu, model.nv)
    cx.issue('mul_rows', products, moment, qvel)
    speed = cx.temp(model.nu, 1)
    cx.issue('sum_cols', speed, products)
    cx.release(products)
    velocity = cx.select(enabled, speed, 0.)
    emf = cx.binary('mul', flux, velocity)
    applied = cx.select(enabled, _clip(cx, voltage, cx.binary('neg', vmax), vmax), 0.)
    equilibrium = emit_div(cx, cx.binary('sub', applied, emf), resistance)
    dynamic = cx.binary('greater', inductance, zero)
    exponent = emit_div(cx, cx.binary('mul', cx.binary('neg', step), resistance), cx.select(dynamic, inductance, 1.))
    decay, delta = _decay(cx, exponent)
    transient = cx.binary('sub', cx.binary('mul', previous, decay), cx.binary('mul', equilibrium, delta))
    limited = _clip(cx, cx.select(dynamic, transient, equilibrium), cx.binary('neg', imax), imax)
    current = cx.select(enabled, limited, 0.)
    history = cx.select(enabled, current, fields['previous'])
    force = cx.binary('mul', flux, current)
    contributions = _math._scale(cx, force, moment)
    load = cx.binary('copy', contributions.rows(0, 1))
    for row in range(1, model.nu):
        cx.issue('add', load, load, contributions.rows(row, 1))
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('lt', bad, valid, 1.)
    power = cx.binary('mul', velocity, force)
    loss = cx.binary('mul', resistance, cx.binary('mul', current))
    return retained, flux, velocity, emf, applied, current, force, load, power, loss, history, bad


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    nu, nv = model.nu, model.nv
    sizes = ((nu, nv), (1, nv)) + ((nu, 1),) * 4 + ((nu, 12),)
    cx.fields.update({name: cx.temp(*size) for name, size in zip(BINDING.reads[:-1], sizes, strict=True)})
    cx.fields['valid'] = cx.temp(1, 1, nl.int32)
    outputs = tuple(tile.slot for tile in emit(cx, model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, voltage, previous, temperature, retention, motor, valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (actuator_moment, qvel, voltage, previous, temperature, retention, motor, valid)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * len(sizes) + (np.int32,))
