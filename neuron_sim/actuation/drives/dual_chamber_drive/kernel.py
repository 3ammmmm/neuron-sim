"""Double-acting drives with resident A/B pressure state across Euler substeps."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

DualChamberResult = namedtuple('DualChamberResult', (
    'pressure', 'volume', 'supply_flow', 'return_flow', 'leakage', 'actuator_force', 'qfrc_actuator', 'valid_volume'))
BINDING = Binding('dual_chamber_drive', (
    'pressure', 'ctrl', 'supply_pressure', 'return_pressure', 'actuator_length', 'actuator_velocity',
    'actuator_moment', 'area', 'volume0', 'bulk_modulus', 'valve_coef', 'leak_coef', 'forcerange',
    'timestep', 'enabled'), DualChamberResult._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[1:])


def _pair(cx, first, second):
    pair = cx.temp(first.shape[0], 2)
    cx.issue('copy', pair.cols(0), first)
    cx.issue('copy', pair.cols(1), second)
    return pair


def _geometry(cx):
    fields = cx.fields
    area = fields['area']
    signed = cx.binary('copy', area)
    cx.issue('neg', signed.cols(1), area.cols(1))
    volume, swept = cx.temp(*area.shape), cx.temp(*area.shape)
    end = cx.temp(*area.shape)
    for side in range(2):
        cx.issue('mul', volume.cols(side), signed.cols(side), fields['actuator_length'])
        cx.issue('mul', swept.cols(side), signed.cols(side), fields['actuator_velocity'])
        cx.issue('mul', end.cols(side), swept.cols(side), fields['timestep'])
    cx.issue('add', volume, fields['volume0'], volume)
    cx.issue('add', end, volume, end)
    fields['volume'] = volume
    valid = cx.binary('fill', fields['ctrl'], 1.)
    zero = cx.binary('fill', volume, 0.)
    for endpoint in (volume, end):
        positive = cx.binary('greater', endpoint, zero)
        exponent = cx.binary('mask_bits', endpoint, 0x7f800000)
        finite = cx.binary('le', exponent, 2.**127)
        cx.issue('mul', positive, positive, finite)
        for side in range(2):
            cx.issue('mul', valid, valid, positive.cols(side))
        for tile in (positive, exponent, finite):
            cx.release(tile)
    cx.release(end)
    cx.release(zero)
    fields['valid_volume'] = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', fields['valid_volume'], valid)
    active = cx.select(fields['enabled'], valid, 0.)
    cx.release(valid)
    mask = _pair(cx, active, active)
    start = cx.select(mask, volume, 1.)
    motion = cx.select(mask, swept, 0.)
    cx.release(swept)
    return signed, active, mask, start, motion


def _ports(cx, active):
    fields = cx.fields
    command = cx.select(active, fields['ctrl'], 0.)
    reverse = cx.binary('lt', command, 0.)
    opening = cx.binary('abs', command)
    saturated = cx.binary('ge', opening, 1.)
    unity = cx.binary('fill', opening, 1.)
    cx.issue('copy_if', opening, unity, saturated)
    cx.issue('mul', opening, opening, fields['valve_coef'])
    zero = cx.binary('fill', opening, 0.)
    forward_gain = cx.select(reverse, zero, opening)
    reverse_gain = cx.select(reverse, opening, 0.)
    inlet = _pair(cx, forward_gain, reverse_gain)
    outlet = _pair(cx, reverse_gain, forward_gain)
    for tile in (command, reverse, opening, saturated, unity, zero, forward_gain, reverse_gain):
        cx.release(tile)
    pressures = []
    for name in ('supply_pressure', 'return_pressure'):
        value = cx.select(active, fields[name], 0.)
        pressures.append(_pair(cx, value, value))
        cx.release(value)
    return inlet, outlet, *pressures


def _flow(cx, gain, upstream, downstream):
    drop = cx.binary('sub', upstream, downstream)
    blocked = cx.binary('le', drop, 0.)
    unity = cx.binary('fill', drop, 1.)
    cx.issue('copy_if', drop, unity, blocked)
    cx.release(unity)
    inverse = emit_rsqrt(cx, drop)
    cx.issue('mul', drop, drop, inverse)
    cx.release(inverse)
    zero = cx.binary('fill', drop, 0.)
    cx.issue('copy_if', drop, zero, blocked)
    cx.release(zero)
    cx.release(blocked)
    cx.issue('mul', drop, drop, gain)
    return drop


def _transmit(cx, signed, state, active):
    fields = cx.fields
    moment, bounds = fields['actuator_moment'], fields['forcerange']
    thrust = cx.binary('mul', signed, state)
    raw = cx.binary('add', thrust.cols(0), thrust.cols(1))
    cx.release(thrust)
    for left, right, bound in ((bounds.cols(0), raw, bounds.cols(0)), (raw, bounds.cols(1), bounds.cols(1))):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', raw, bound, outside)
        cx.release(outside)
    force = cx.select(active, raw, 0.)
    cx.release(raw)
    terms = cx.binary('fill', moment, 0.)
    for axis in range(moment.shape[1]):
        cx.issue('copy_if', terms.cols(axis), moment.cols(axis), active)
        cx.issue('mul', terms.cols(axis), terms.cols(axis), force)
    load = cx.binary('copy', terms.rows(0, 1))
    for drive in range(1, moment.shape[0]):
        cx.issue('add', load, load, terms.rows(drive, 1))
    cx.release(terms)
    fields.update(actuator_force=force, qfrc_actuator=load)


def emit(cx, substeps):
    fields = cx.fields
    signed, active, mask, start, swept = _geometry(cx)
    inlet, outlet, supply, tank = _ports(cx, active)
    state = cx.select(mask, fields['pressure'], 0.)
    step = cx.binary('scale', fields['timestep'], 1. / substeps)
    factor = cx.binary('mul', step, fields['bulk_modulus'])
    gain = _pair(cx, factor, factor)
    cx.release(factor)
    for index in range(substeps):
        inflow = _flow(cx, inlet, supply, state)
        outflow = _flow(cx, outlet, state, tank)
        leak = cx.binary('sub', state.cols(0), state.cols(1))
        cx.issue('mul', leak, leak, fields['leak_coef'])
        net = cx.binary('sub', inflow, outflow)
        cx.issue('sub', net, net, swept)
        cx.issue('sub', net.cols(0), net.cols(0), leak)
        cx.issue('add', net.cols(1), net.cols(1), leak)
        cx.issue('mul', net, gain, net)
        volume = start
        if index:
            elapsed = cx.binary('scale', step, float(index))
            volume = _pair(cx, elapsed, elapsed)
            cx.release(elapsed)
            cx.issue('mul', volume, volume, swept)
            cx.issue('add', volume, start, volume)
        delta = emit_div(cx, net, volume)
        cx.issue('add', state, state, delta)
        cx.release(delta)
        cx.release(net)
        if index:
            cx.release(volume)
        if index + 1 < substeps:
            for tile in (inflow, outflow, leak):
                cx.release(tile)
    fields.update(pressure=cx.select(mask, state, fields['pressure']), supply_flow=inflow,
                  return_flow=outflow, leakage=leak)
    _transmit(cx, signed, state, active)
    for tile in (signed, active, mask, start, swept, inlet, outlet, supply, tank, state, step, gain):
        cx.release(tile)


def build(nu, nv, substeps, G=1):
    if any(type(size) is not int or size < 1 for size in (nu, nv, substeps)):
        raise ValueError('expected positive drive, DOF and substep counts')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        width = 2 if name in ('pressure', 'area', 'volume0', 'forcerange') else 1
        cx.fields[name] = cx.temp(nu, nv if name == 'actuator_moment' else width,
                                  nl.int32 if name == 'enabled' else nl.float32)
    emit(cx, substeps)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(pressure, ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity,
               actuator_moment, area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange, timestep, enabled):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((pressure, ctrl, supply_pressure, return_pressure, actuator_length,
                                        actuator_velocity, actuator_moment, area, volume0, bulk_modulus, valve_coef,
                                        leak_coef, forcerange, timestep, enabled)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], (np.float32,) * (count - 1) + (np.int32,))


def prepare(pressure, ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity,
            actuator_moment, area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange,
            timestep, substeps, *, enabled=True):
    if pressure.ndim != 3 or pressure.shape[-1] != 2 or pressure.dtype != np.float32:
        raise ValueError('expected float32 (nenv, nu, 2) pressure')
    shape = pressure.shape[:2]
    nenv, nu = shape
    if actuator_moment.ndim != 3 or actuator_moment.shape[:2] != shape or actuator_moment.dtype != np.float32:
        raise ValueError('expected float32 (nenv, nu, nv) moment')
    params = area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange
    for value, width in zip(params, (2, 2, 1, 1, 1, 2), strict=True):
        if (value.shape != ((nu, 2) if width == 2 else (nu,)) or value.dtype != np.float32
                or not np.isfinite(value).all()):
            raise ValueError('invalid drive parameter')
    if (any(value <= 0 for param in (area, bulk_modulus) for value in param.flat)
            or any(value < 0 for param in (valve_coef, leak_coef) for value in param)
            or any(lower > upper for lower, upper in forcerange)):
        raise ValueError('invalid coefficients or force range')
    dt = np.asarray(timestep, np.float32)
    enabled = np.broadcast_to(enabled, shape)
    if dt.ndim or not np.isfinite(dt) or dt < 0 or enabled.dtype != np.bool_:
        raise ValueError('expected finite nonnegative timestep and boolean enabled')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    dynamic = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in
               (ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity)]
    model = [np.broadcast_to(value, (nenv, *value.shape)) for value in params]
    return _Data(nenv, np.dtype(np.float32), pressure, *dynamic, actuator_moment, *model,
                 np.broadcast_to(dt, shape), enabled, *(np.empty_like(pressure) for _ in range(3)),
                 np.empty(shape, np.float32), np.empty(shape, np.float32),
                 np.empty((nenv, actuator_moment.shape[2]), np.float32), np.empty(shape, bool))


def run(pressure, ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity,
        actuator_moment, area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange,
        timestep, substeps, *, enabled=True) -> DualChamberResult:
    data = prepare(pressure, ctrl, supply_pressure, return_pressure, actuator_length, actuator_velocity,
                   actuator_moment, area, volume0, bulk_modulus, valve_coef, leak_coef, forcerange,
                   timestep, substeps, enabled=enabled)
    result = build(*data.actuator_moment.shape[1:], int(substeps)).simulate(data)
    return DualChamberResult(*(getattr(result, name) for name in BINDING.writes))
