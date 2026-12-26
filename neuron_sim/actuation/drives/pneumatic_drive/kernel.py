"""Float32 single-chamber air drive on resident NKI tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class PneumaticResult(NamedTuple):
    mass: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    mass_in: np.ndarray
    mass_out: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    valid: np.ndarray


BINDING = Binding('pneumatic_drive', (
    'mass', 'temperature', 'ctrl', 'actuator_length', 'next_length', 'actuator_moment', 'dt',
    'dead_volume', 'piston_area', 'inlet_area', 'exhaust_area', 'supply_pressure', 'supply_temperature',
    'exhaust_pressure', 'back_pressure', 'ambient', 'conductance'), PneumaticResult._fields)


def _check(cx, valid, value, lower=None):
    mask = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', mask, mask, float('inf'))
    cx.issue('mul', valid, valid, mask)
    if lower is not None:
        cx.issue('ge', mask, value, lower)
        cx.issue('mul', valid, valid, mask)
    cx.release(mask)


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    inverse = emit_recip(cx, denominator, seed=_seed, steps=0)
    result = cx.binary('mul', numerator, inverse)
    cx.release(inverse)
    return result


def _nozzle(cx, ratio):
    """7*(r**(10/7)-r**(12/7)), expanded in 1-r on the sonic-limited interval."""
    deficit = cx.binary('offset', ratio, -1.)
    cx.issue('neg', deficit, deficit)
    first = second = 1.
    coefficients = []
    for order in range(1, 15):
        first *= (order - 1 - 10 / 7) / order
        second *= (order - 1 - 12 / 7) / order
        coefficients.append(7 * (first - second))
    factor = cx.binary('fill', ratio, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        cx.issue('mul', factor, factor, deficit)
        cx.issue('offset', factor, factor, coefficient)
    cx.issue('mul', factor, factor, deficit)
    cx.release(deficit)
    return factor


def _flow(cx, fields, initial):
    op = cx.binary
    ctrl = fields['ctrl']
    supply = op('ge', ctrl, 0.)
    upstream = cx.select(supply, fields['supply_pressure'], initial)
    downstream = cx.select(supply, initial, fields['exhaust_pressure'])
    temperature = cx.select(supply, fields['supply_temperature'], fields['temperature'])
    area = cx.select(supply, fields['inlet_area'], fields['exhaust_area'])
    opening = op('abs', ctrl)
    clipped = cx.select(op('le', opening, 1.), opening, 1.)
    ratio = _divide(cx, downstream, upstream)
    critical = (2 / 2.4) ** 3.5
    limited = cx.select(op('ge', ratio, critical), ratio, critical)
    forward = op('greater', upstream, downstream)
    ratio = cx.select(op('mul', forward, op('lt', limited, 1.)), limited, 1.)
    squared = _divide(cx, _nozzle(cx, ratio), op('scale', temperature, 287.))
    safe = cx.select(op('greater', squared, op('fill', squared, 0.)), squared, 1.)
    speed = op('mul', squared, emit_rsqrt(cx, safe))
    rate = op('mul', op('mul', op('mul', area, clipped), upstream), speed)
    return cx.select(supply, rate, 0.), cx.select(op('lt', ctrl, 0.), rate, 0.)


def _pressure(cx, mass, temperature, volume):
    return _divide(cx, cx.binary('mul', cx.binary('scale', mass, 287.), temperature), volume)


def emit(cx, model, constants):
    """Advance resident inputs, committing only complete, physical chamber updates."""
    nu, nv = model
    op = cx.binary
    inputs = cx.fields
    borrowed = set(range(len(cx.shapes))) - cx.free

    def keep(*tiles):
        retained = borrowed.union(tile.slot for tile in tiles)
        for slot in set(range(len(cx.shapes))) - cx.free - retained:
            rows, width = cx.shapes[slot][2:]
            cx.release(conv.Tile(slot, 0, rows, 0, width))

    valid = op('fill', inputs['mass'], 1.)
    positive = ('mass', 'temperature', 'piston_area', 'supply_pressure', 'supply_temperature', 'ambient', 'dt')
    signed = ('ctrl', 'actuator_length', 'next_length')
    moment = inputs['actuator_moment']
    for name in BINDING.reads:
        if name != 'actuator_moment':
            _check(cx, valid, inputs[name], 2.**-149 if name in positive else None if name in signed else 0.)
    for column in range(nv):
        _check(cx, valid, moment.cols(column))
    fields = {name: cx.select(valid, inputs[name], 1. if name in positive else 0.)
              for name in BINDING.reads if name != 'actuator_moment'}
    mass, temp, dt = fields['mass'], fields['temperature'], fields['dt']
    area = fields['piston_area']

    def physical(value):
        _check(cx, valid, value, 2.**-149)
        return cx.select(valid, value, 1.)

    volume, end = (physical(op('add', fields['dead_volume'], op('mul', area, fields[key])))
                   for key in ('actuator_length', 'next_length'))
    initial = physical(_pressure(cx, mass, temp, volume))
    keep(valid, volume, end, initial, *fields.values())
    rate_in, rate_out = _flow(cx, fields, initial)
    keep(valid, volume, end, initial, rate_in, rate_out, *fields.values())
    updated = physical(op('add', mass, op('mul', dt, op('sub', rate_in, rate_out))))
    heat = op('mul', fields['conductance'], op('sub', fields['ambient'], temp))
    work = op('mul', initial, op('sub', end, volume))
    enthalpy = op('sub', op('scale', fields['supply_temperature'], 1004.5), op('scale', temp, 717.5))
    net = op('sub', op('mul', rate_in, enthalpy), op('mul', op('scale', rate_out, 287.), temp))
    energy = op('sub', op('mul', dt, op('add', net, heat)), work)
    final = physical(op('add', temp, _divide(cx, energy, op('scale', updated, 717.5))))
    pressure = physical(_pressure(cx, updated, final, end))
    force = op('mul', op('sub', pressure, fields['back_pressure']), area)
    _check(cx, valid, force)
    keep(valid, updated, final, pressure, rate_in, rate_out, force)
    loads = cx.temp(nu, nv)
    for column in range(nv):
        load = loads.cols(column)
        arm = cx.select(valid, moment.cols(column), 0.)
        cx.issue('mul', load, arm, force)
        cx.release(arm)
        _check(cx, valid, load)
    generalized = cx.temp(1, nv)
    for column in range(nv):
        clean = cx.select(valid, loads.cols(column), 0.)
        cx.issue('copy', loads.cols(column), clean)
        cx.release(clean)
    cx.issue('copy', generalized, loads.rows(0, 1))
    for row in range(1, nu):
        cx.issue('add', generalized, generalized, loads.rows(row, 1))
    flag = cx.temp(nu, 1, nl.int32)
    cx.issue('copy', flag, valid)
    outputs = (cx.select(valid, updated, inputs['mass']), cx.select(valid, final, inputs['temperature']),
               *(cx.select(valid, value, 0.) for value in (pressure, rate_in, rate_out, force)), generalized, flag)
    keep(*outputs)
    inputs.update(zip(BINDING.writes, outputs, strict=True))


def build(m=None, G=1, *, nu=None, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nu=m.nu, nv=m.nv))
    if any(type(size) is not int or size < 1 for size in (nu, nv)):
        raise ValueError('expected positive nu and nv')
    cx = conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(nu, nv if name == 'actuator_moment' else 1)
    emit(cx, (nu, nv), ())
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(indices)

    @nki.jit
    def kernel(mass, temperature, ctrl, actuator_length, next_length, actuator_moment, dt, dead_volume,
               piston_area, inlet_area, exhaust_area, supply_pressure, supply_temperature, exhaust_pressure,
               back_pressure, ambient, conductance):
        sources = (mass, temperature, ctrl, actuator_length, next_length, actuator_moment, dt, dead_volume,
                   piston_area, inlet_area, exhaust_area, supply_pressure, supply_temperature, exhaust_pressure,
                   back_pressure, ambient, conductance)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        conv.execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(BINDING.reads)])


def run(mass, temperature, ctrl, actuator_length, next_length, actuator_moment, dt, *,
        dead_volume, piston_area, inlet_area, exhaust_area, supply_pressure, supply_temperature,
        exhaust_pressure, back_pressure, ambient=293.15, conductance=0, G=1):
    """Broadcast the standalone actuator inputs and simulate each physical batch."""
    mass, temperature = map(np.asarray, (mass, temperature))
    if mass.ndim != 2 or mass.dtype != np.float32 or temperature.shape != mass.shape or temperature.dtype != mass.dtype:
        raise ValueError('expected matching float32 mass and temperature matrices')
    moment = np.asarray(actuator_moment, np.float32)
    if moment.ndim != 3 or moment.shape[:2] != mass.shape:
        raise ValueError('expected (nenv, nu, nv) actuator_moment')
    dt = np.asarray(dt, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')
    nenv, nu, nv = moment.shape
    values = (mass, temperature, ctrl, actuator_length, next_length, moment, dt, dead_volume, piston_area,
              inlet_area, exhaust_area, supply_pressure, supply_temperature, exhaust_pressure, back_pressure,
              ambient, conductance)
    data = SimpleNamespace(nenv=nenv)
    for name, value in zip(BINDING.reads, values, strict=True):
        shape = moment.shape if name == 'actuator_moment' else mass.shape
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), shape))
    result = PneumaticResult(*(np.empty(mass.shape, np.float32) for _ in range(6)),
                             np.zeros((nenv, nv), np.float32), np.empty(mass.shape, bool))
    if mass.size:
        program = build(G=G, nu=nu, nv=nv)
        width = 128 * G
        for batch, args in enumerate(program.batches(data)):
            for target, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, -1)[:len(chunk)]
    return result
