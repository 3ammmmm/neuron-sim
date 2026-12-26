"""One joint float32 drive drift and winding step on resident tiles."""

from dataclasses import dataclass, field
from math import factorial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.drives.parameter_drift.kernel import _noise_factor
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

_MASKS = ('frozen', 'reset')
BINDING = Binding('drive_parameter_drift', (
    'actuator_moment', 'qvel', 'voltage', 'timestep', 'baseline', 'lower', 'upper', 'tau', 'sigma',
    'inductance', 'voltage_limit', 'current_limit', 'innovation', 'mixing', 'parameters', 'current', *_MASKS,
), ('parameters', 'current', 'actuator_velocity', 'actuator_force', 'qfrc_actuator', 'copper_loss', 'viscous_loss'))
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


@dataclass(frozen=True)
class DriveSpec:
    ndrive: int
    nv: int
    ninnovation: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(actuator_moment, qvel, voltage, timestep, baseline, bounds, tau, sigma, inductance, voltage_limit,
         current_limit, innovation, *, mixing=None, history=None, frozen=False, reset=False):
    """Pack inputs; pass the returned simulator Data as history on the next frame."""
    nenv, drives, nv = actuator_moment.shape
    shape = (nenv, drives, 3)

    def check(value, expected):
        if value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f'expected finite float32 {expected}')
        return value

    def shared(value):
        return np.broadcast_to(value, (nenv, *value.shape))

    def expand(value, dtype):
        if value.shape not in ((), (nenv,)) or value.dtype != dtype:
            raise ValueError('expected scalar or per-environment field')
        return np.broadcast_to(value.reshape(-1, 1, 1), shape)

    check(actuator_moment, (nenv, drives, nv))
    check(qvel, (nenv, nv))
    check(voltage, (nenv, drives))
    for value in (baseline, tau, sigma):
        check(value, (drives, 3))
    check(bounds, (drives, 3, 2))
    lower, upper = bounds[..., 0], bounds[..., 1]
    if (np.any(lower < 0) or np.any(lower[:, 0] == 0) or np.any(baseline < lower) or np.any(baseline > upper)
            or np.any(tau <= 0) or np.any(sigma < 0)):
        raise ValueError('invalid drift parameters')
    for value in (inductance, voltage_limit, current_limit):
        if np.any(check(value, (drives,)) < 0):
            raise ValueError('negative inductance or limit')
    dt = expand(np.asarray(timestep, np.float32), np.float32)
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('invalid timestep')
    frozen, reset = (expand(np.asarray(mask), np.bool_) for mask in (frozen, reset))
    if mixing is None:
        mixing = np.eye(3 * drives, dtype=np.float32).reshape(drives, 3, -1)
    if innovation.ndim != 2:
        raise ValueError('expected innovation matrix')
    check(innovation, (nenv, innovation.shape[1]))
    check(mixing, (drives, 3, innovation.shape[1]))
    parameters, current = shared(baseline), np.zeros_like(voltage)
    if history is not None:
        parameters = check(history.parameters, shape)
        current = check(history.current, voltage.shape)
        if (np.any(((parameters < lower) | (parameters > upper)) & ~reset)
                or np.any((np.abs(current) > current_limit) & ~reset[..., 0])):
            raise ValueError('history outside physical limits')
    return _Data(nenv, np.float32, actuator_moment, qvel, voltage, dt, shared(baseline), shared(lower),
                 shared(upper), shared(tau), shared(sigma), shared(inductance), shared(voltage_limit),
                 shared(current_limit), innovation, shared(mixing), parameters, current, frozen, reset,
                 np.empty_like(voltage), np.empty_like(voltage), np.empty_like(qvel), np.empty_like(voltage),
                 np.empty_like(voltage))


def _clip(cx, value, upper, lower=None):
    bottom = cx.binary('neg', upper) if lower is None else lower
    mask = cx.binary('greater', bottom, value)
    cx.issue('copy_if', value, bottom, mask)
    cx.issue('greater', mask, value, upper)
    cx.issue('copy_if', value, upper, mask)
    cx.release(mask)
    if lower is None:
        cx.release(bottom)


def _drift(cx):
    fields = cx.fields
    base = fields['baseline']
    prior = cx.select(fields['reset'], base, fields['parameters'])
    rate = emit_div(cx, fields['timestep'], fields['tau'])
    cx.issue('neg', rate, rate)
    decay = emit_exp(cx, rate)
    amplitude = _noise_factor(cx, rate)
    cx.release(rate)
    products = cx.binary('mul_rows', fields['mixing'], fields['innovation'])
    noise = cx.temp(*base.shape)
    cx.issue('sum_cols', noise, products)
    cx.release(products)
    cx.issue('mul', amplitude, amplitude, fields['sigma'])
    cx.issue('mul', amplitude, amplitude, noise)
    cx.release(noise)
    result = cx.binary('sub', prior, base)
    cx.issue('mul', result, result, decay)
    cx.release(decay)
    cx.issue('add', result, base, result)
    cx.issue('add', result, result, amplitude)
    cx.release(amplitude)
    _clip(cx, result, fields['upper'], fields['lower'])
    zero_time = cx.binary('le', fields['timestep'], 0.)
    cx.issue('copy_if', result, prior, zero_time)
    cx.issue('copy_if', result, prior, fields['frozen'])
    cx.release(zero_time)
    cx.release(prior)
    fields['parameters'] = result


def _response(cx, exponent):
    """Compute both winding weights from -expm1(x) within one time constant."""
    decay = emit_exp(cx, exponent)
    response = cx.binary('fill', exponent, 1.)
    cx.issue('sub', response, response, decay)
    small = cx.binary('ge', exponent, -1.)
    local = cx.select(small, exponent, 0.)
    series = cx.binary('scale', local, -1 / factorial(11))
    for order in range(10, 0, -1):
        cx.issue('offset', series, series, -1 / factorial(order))
        cx.issue('mul', series, series, local)
    cx.issue('copy_if', response, series, small)
    cx.issue('fill', local, local, 1.)
    cx.issue('sub', local, local, series)
    cx.issue('copy_if', decay, local, small)
    for tile in (small, local, series):
        cx.release(tile)
    return decay, response


def _winding(cx, resistance, constant):
    fields = cx.fields
    drives = resistance.shape[0]
    dt = fields['timestep'].rows(0, drives)
    zero = cx.binary('fill', resistance, 0.)
    prior = cx.select(fields['reset'].rows(0, drives), zero, fields['current'])
    dynamic = cx.binary('greater', fields['inductance'], zero)
    cx.release(zero)
    safe = cx.select(dynamic, fields['inductance'], 1.)
    numerator = cx.binary('neg', dt)
    cx.issue('mul', numerator, numerator, resistance)
    exponent = emit_div(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    decay, response = _response(cx, exponent)
    cx.release(exponent)
    volts = cx.binary('copy', fields['voltage'])
    _clip(cx, volts, fields['voltage_limit'])
    emf = cx.binary('mul', constant, fields['actuator_velocity'])
    cx.issue('sub', volts, volts, emf)
    cx.release(emf)
    equilibrium = emit_div(cx, volts, resistance)
    cx.release(volts)
    cx.issue('mul', response, response, equilibrium)
    cx.issue('mul', decay, decay, prior)
    cx.issue('add', decay, decay, response)
    cx.release(response)
    cx.issue('copy_if', equilibrium, decay, dynamic)
    cx.release(decay)
    _clip(cx, equilibrium, fields['current_limit'])
    zero_time = cx.binary('le', dt, 0.)
    cx.issue('mul', dynamic, dynamic, zero_time)
    cx.issue('copy_if', equilibrium, prior, dynamic)
    cx.issue('copy_if', equilibrium, prior, fields['frozen'].rows(0, drives))
    for tile in (prior, dynamic, zero_time):
        cx.release(tile)
    fields['current'] = equilibrium


def emit(cx, model):
    fields = cx.fields
    _drift(cx)
    resistance, constant, damping = (_conv.gather_static(cx, fields['parameters'], range(channel, 3 * model.ndrive, 3))
                                     for channel in range(3))
    moment = fields['actuator_moment']
    products = cx.binary('mul_rows', moment, fields['qvel'])
    velocity = fields['actuator_velocity']
    cx.issue('sum_cols', velocity, products)
    _winding(cx, resistance, constant)
    current, force = fields['current'], fields['actuator_force']
    cx.issue('mul', force, constant, current)
    drag = cx.binary('mul', damping, velocity)
    cx.issue('sub', force, force, drag)
    cx.release(drag)
    for name, value, coefficient in (('copper_loss', current, resistance), ('viscous_loss', velocity, damping)):
        cx.issue('mul', fields[name], value, value)
        cx.issue('mul', fields[name], coefficient, fields[name])
    for tile in (resistance, constant, damping):
        cx.release(tile)
    for axis in range(model.nv):
        cx.issue('mul', products.cols(axis), moment.cols(axis), force)
    load = fields['qfrc_actuator']
    cx.issue('copy', load, products.rows(0, 1))
    for drive in range(1, model.ndrive):
        cx.issue('add', load, load, products.rows(drive, 1))
    cx.release(products)


def build(m: DriveSpec, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    drives, nv, samples = model.ndrive, model.nv, model.ninnovation
    sizes = dict(actuator_moment=(drives, nv), qvel=(1, nv), qfrc_actuator=(1, nv),
                 innovation=(1, samples), mixing=(3 * drives, samples))
    for name in ('timestep', 'baseline', 'lower', 'upper', 'tau', 'sigma', 'parameters', *_MASKS):
        sizes[name] = (3 * drives, 1)
    for name in BINDING.reads + BINDING.writes[2:]:
        cx.fields[name] = cx.temp(*sizes.get(name, (drives, 1)), nl.int32 if name in _MASKS else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(moment, qvel, voltage, timestep, baseline, lower, upper, tau, sigma, inductance, voltage_limit,
               current_limit, innovation, mixing, parameters, current, frozen, reset):
        inputs = (moment, qvel, voltage, timestep, baseline, lower, upper, tau, sigma, inductance, voltage_limit,
                  current_limit, innovation, mixing, parameters, current, frozen, reset)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)
