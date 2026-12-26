"""Local electrothermal frame. Rebind voltage before feeding the returned frame back."""

from math import factorial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, Model, Option, make_data_class

_DRIVE = ('timestep', 'resistance', 'inductance', 'torque_constant', 'current_limit', 'ambient',
          'capacity', 'conductance', 'onset', 'cutoff')
_BUS = ('source_voltage', 'bus_resistance')
BINDING = Binding(
    'drive_electrothermal',
    ('actuator_moment', 'qvel', 'voltage', 'current', 'temperature', 'bus_voltage', 'enabled', *_DRIVE, *_BUS),
    ('actuator_velocity', 'voltage', 'available_current', 'current', 'actuator_force', 'qfrc_actuator',
     'copper_loss', 'cooling_power', 'temperature', 'electrical_power', 'group_power', 'bus_current',
     'bus_voltage', 'bad_env'))
Frame = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def bind(actuator_moment, qvel, voltage, current, temperature, bus_voltage, group, timestep, *,
         enabled=True, **parameters):
    """Return a topology-only Model and a float32 frame with broadcast runtime parameters."""
    nenv, nu, nv = actuator_moment.shape
    ngroup = bus_voltage.shape[1]
    group = np.asarray(group)
    if (min(nu, nv, ngroup) < 1 or group.shape != (nu,) or group.dtype.kind not in 'iu'
            or (group < 0).any() or (group >= ngroup).any()):
        raise ValueError('invalid dimensions or drive group')
    model = Model(Option(), dict(nu=nu, nv=nv, ngroup=ngroup), dict(group=group.copy()), {}, np.float32)
    fields = dict(actuator_moment=actuator_moment, qvel=qvel, voltage=voltage, current=current,
                  temperature=temperature, bus_voltage=bus_voltage)
    if any(value.dtype != np.float32 or value.shape != (nenv, *_tail(model, name))
           for name, value in fields.items()):
        raise ValueError('expected matching float32 transmission and drive state')
    fields['enabled'] = np.broadcast_to(enabled, (nenv, nu))
    if fields['enabled'].dtype != np.bool_ or np.ndim(timestep) or set(parameters) != set(_DRIVE[1:] + _BUS):
        raise ValueError('expected boolean enabled, scalar timestep and drive and supply parameters')
    parameters['timestep'] = timestep
    for name, value in parameters.items():
        array = np.broadcast_to(np.asarray(value, np.float32), _tail(model, name))
        if not np.isfinite(array).all():
            raise ValueError(name)
        if name in ('timestep', 'resistance', 'capacity', 'source_voltage') and (array <= 0).any():
            raise ValueError(name)
        if name not in ('ambient', 'onset', 'cutoff') and (array < 0).any():
            raise ValueError(name)
        fields[name] = np.broadcast_to(array, (nenv, *array.shape))
    if (fields['onset'] >= fields['cutoff']).any():
        raise ValueError('invalid thermal thresholds')
    for name in BINDING.writes:
        if name not in fields:
            fields[name] = np.empty((nenv, *_tail(model, name)), bool if name == 'bad_env' else np.float32)
    return model, Frame(nenv, np.float32, **fields)


def _tail(model, name):
    if name == 'actuator_moment':
        return model.nu, model.nv
    if name in ('qvel', 'qfrc_actuator'):
        return (model.nv,)
    if name in (*_BUS, 'bus_voltage', 'bus_current', 'group_power'):
        return (model.ngroup,)
    return () if name == 'bad_env' else (model.nu,)


def _vector_seed(cx, denominator):
    return cx.binary('recip_exact', denominator)


def _ratio(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=_vector_seed, steps=0)


def _clip(cx, value, upper, signed=False):
    lower = cx.binary('neg', upper) if signed else cx.binary('fill', upper, 0.)
    result = cx.select(cx.binary('greater', lower, value), lower, value)
    cx.issue('copy_if', result, upper, cx.binary('greater', result, upper))
    return result


def _response(cx, exponent):
    """exp(x), -expm1(x) for x <= 0; avoid cancellation in short steps."""
    decay = emit_exp(cx, exponent)
    small = cx.binary('ge', exponent, -.5)
    arg = cx.select(small, exponent, 0.)
    series = cx.binary('fill', arg, -1. / factorial(9))
    for degree in range(8, 0, -1):
        cx.issue('mul', series, series, arg)
        cx.issue('offset', series, series, -1. / factorial(degree))
    cx.issue('mul', series, series, arg)
    response = cx.binary('sub', cx.binary('fill', decay, 1.), decay)
    cx.issue('copy_if', response, series, small)
    return decay, response


def _valid(cx, inputs, outputs, supply, source):
    op = cx.binary
    good = op('ge', supply, 0.)
    cx.issue('mul', good, good, op('le', op('greater', supply, source), 0.))
    masks = {good.shape: good}
    for tile in (*inputs, *outputs):
        bits = op('mask_bits', tile, 0x7f800000)
        finite = op('le', bits, float(np.finfo(np.float32).max))
        cx.release(bits)
        if tile.shape in masks:
            mask = masks[tile.shape]
            cx.issue('mul', mask, mask, finite)
            cx.release(finite)
        else:
            masks[tile.shape] = finite
    valid = cx.temp(1, 1)
    cx.issue('fill', valid, valid, 1.)
    for (rows, width), mask in masks.items():
        if width > 1:
            reduced = cx.temp(rows, 1)
            cx.issue('min_cols', reduced, mask)
            mask = reduced
        for index in range(rows):
            cx.issue('mul', valid, valid, mask.rows(index, 1))
    return valid


def emit(cx, model, constants=()):
    fields, op = cx.fields, cx.binary
    group = tuple(map(int, model.group))
    raw, speed, request, old, start, supply, enabled = (fields[name] for name in BINDING.reads[:7])
    dt, resistance, inductance, constant, limit, ambient, capacity, conductance, onset, cutoff = (
        fields[name] for name in _DRIVE)
    source, internal = (fields[name] for name in _BUS)
    moment = cx.temp(model.nu, model.nv)
    cx.issue('fill', moment, moment, 0.)
    for axis in range(model.nv):
        cx.issue('copy_if', moment.cols(axis), raw.cols(axis), enabled)
    command = cx.select(enabled, request, 0.)
    previous = cx.select(enabled, old, 0.)
    velocity = cx.temp(model.nu, 1)
    cx.issue('sum_cols', velocity, op('mul_rows', moment, speed))
    bus = _conv.gather_static(cx, supply, group)
    applied = _clip(cx, command, bus, True)
    ramp = _ratio(cx, op('sub', cutoff, start), op('sub', cutoff, onset))
    scale = cx.select(op('greater', start, onset), _clip(cx, ramp, op('fill', limit, 1.)), 1.)
    fraction = cx.select(op('greater', source, supply), _ratio(cx, supply, source), 1.)
    fraction = _conv.gather_static(cx, fraction, group)
    available = cx.select(enabled, op('mul', op('mul', limit, scale), fraction), 0.)
    steady = emit_div(cx, op('sub', applied, op('mul', constant, velocity)), resistance)
    dynamic = op('greater', inductance, op('fill', inductance, 0.))
    exponent = emit_div(cx, op('neg', op('mul', dt, resistance)), cx.select(dynamic, inductance, 1.))
    decay, response = _response(cx, exponent)
    transient = op('add', op('mul', previous, decay), op('mul', steady, response))
    current = _clip(cx, cx.select(dynamic, transient, steady), available, True)
    force = op('mul', constant, current)
    contributions = cx.temp(model.nu, model.nv)
    for axis in range(model.nv):
        cx.issue('mul', contributions.cols(axis), moment.cols(axis), force)
    load = op('fill', speed, 0.)
    for drive in range(model.nu):
        cx.issue('add', load, load, contributions.rows(drive, 1))
    cx.release(contributions)

    loss = op('mul', resistance, op('mul', current))
    cooling = cx.select(enabled, op('mul', conductance, op('sub', start, ambient)), 0.)
    rate = emit_div(cx, dt, capacity)
    thermal = op('mul', conductance, rate)
    _, response = _response(cx, op('neg', thermal))
    cooled = op('greater', thermal, op('fill', thermal, 0.))
    gain = cx.select(cooled, emit_div(cx, response, cx.select(cooled, conductance, 1.)), rate)
    updated = cx.select(enabled, op('add', start, op('mul', gain, op('sub', loss, cooling))), start)
    power = op('mul', applied, current)
    demand = op('fill', supply, 0.)
    _conv.scatter_add_static(cx, demand, group, power)
    powered = op('greater', supply, op('fill', supply, 0.))
    draw = cx.select(powered, _ratio(cx, demand, cx.select(powered, supply, 1.)), 0.)
    next_bus = _clip(cx, op('sub', source, op('mul', internal, draw)), source)

    outputs = (velocity, applied, available, current, force, load, loss, cooling, updated, power,
               demand, draw, next_bus)
    valid = _valid(cx, (moment, speed, command, previous, start, supply), outputs, supply, source)
    masks = {}
    for name, tile in zip(BINDING.writes[:-1], outputs, strict=True):
        if tile.shape not in masks:
            rows, width = tile.shape
            mask = cx.temp(rows, width)
            for row in range(rows):
                for col in range(width):
                    cx.issue('copy', mask.rows(row, 1).cols(col), valid)
            masks[tile.shape] = mask
        fields[name] = cx.select(masks[tile.shape], tile, 0.)
    fields['bad_env'] = cx.temp(1, 1, nl.int32)
    cx.issue('le', fields['bad_env'], valid, 0.)


def build(m: Model, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group_width):
    cx = _conv.Context(group_width)
    for name in BINDING.reads:
        tail = _tail(model, name)
        shape = (1, model.nv) if name == 'qvel' else (*tail, 1)[:2]
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'enabled' else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(actuator_moment, qvel, voltage, current, temperature, bus_voltage, enabled, timestep, resistance,
               inductance, torque_constant, current_limit, ambient, capacity, conductance, onset, cutoff,
               source_voltage, bus_resistance):
        inputs = (actuator_moment, qvel, voltage, current, temperature, bus_voltage, enabled, timestep, resistance,
                  inductance, torque_constant, current_limit, ambient, capacity, conductance, onset, cutoff,
                  source_voltage, bus_resistance)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    types = tuple(np.int32 if name == 'enabled' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group_width, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(types)], types)
