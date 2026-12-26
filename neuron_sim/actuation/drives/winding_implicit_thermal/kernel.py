"""Standalone backward-Euler winding step on resident float32 tiles."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'winding_implicit_thermal',
    ('voltage', 'actuator_velocity', 'current', 'temperature', 'timestep', 'rated', 'reference_temperature',
     'temperature_coefficient', 'inductance', 'torque_constant', 'ambient', 'capacity', 'conductance'),
    ('current', 'temperature', 'resistance', 'torque', 'heat', 'electrical_residual', 'thermal_residual', 'valid'),
)
WindingResult = namedtuple('WindingResult', BINDING.writes)
_FIELDS = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
_Data = make_data_class(_FIELDS)
ROUNDS = 64


def emit(cx, model, constants):
    """Emit setup, one loop body and commit; return the body slice for fori_loop."""
    inputs = tuple(cx.fields[name] for name in BINDING.reads)
    (volts, speed, previous, start, dt, rated, reference, alpha, inductance, constant, ambient,
     capacity, cooling) = inputs
    op = cx.binary
    valid = cx.fields['valid']
    zero = op('fill', start, 0.)
    cx.issue('fill', valid, valid, 1.)

    def require(mask):
        cx.issue('mul', valid, valid, mask)
        cx.release(mask)

    def finite(field):
        magnitude = op('abs', field)
        require(op('le', magnitude, float(np.finfo(np.float32).max)))
        cx.release(magnitude)

    def ohms(temp):
        value = op('sub', temp, reference)
        cx.issue('mul', value, alpha, value)
        cx.issue('offset', value, value, 1.)
        cx.issue('mul', value, rated, value)
        return value

    def inverse(denominator):
        safe = cx.select(valid, denominator, 1.)
        result = emit_recip(cx, safe)
        cx.release(safe)
        return result

    for field in inputs:
        finite(field)
    for field in (rated, capacity, dt):
        require(op('greater', field, zero))
    for field in (alpha, inductance, constant, cooling):
        require(op('ge', field, 0.))
    initial = ohms(start)
    require(op('greater', initial, zero))
    cx.release(initial)
    loss = op('mul', dt, cooling)
    effective = op('add', capacity, loss)
    inv_capacity = inverse(effective)
    fraction = op('mul', loss, inv_capacity)
    passive = op('sub', ambient, start)
    cx.issue('mul', passive, fraction, passive)
    cx.issue('add', passive, start, passive)
    cx.release(fraction)
    base = ohms(passive)
    require(op('greater', base, zero))
    emf = op('mul', constant, speed)
    source = op('sub', volts, emf)
    cx.issue('mul', source, dt, source)
    flux = op('mul', inductance, previous)
    cx.issue('add', flux, flux, source)
    drive = cx.select(valid, flux, 0.)
    cx.release(flux)
    cx.release(source)
    bound = op('scale', inductance, 4.)
    cx.issue('mul', base, dt, base)
    cx.issue('add', base, inductance, base)
    larger = op('greater', base, bound)
    cx.issue('copy_if', bound, base, larger)
    cx.release(larger)
    cx.release(base)
    upper = inverse(bound)
    cx.release(bound)
    cx.issue('mul', upper, drive, upper)
    cx.issue('mul', upper, drive, upper)
    cx.issue('mul', upper, upper, inv_capacity)
    cx.release(inv_capacity)
    lower = op('copy', zero)

    begin = len(cx.ops)
    before = cx.instructions.copy()
    rise = op('sub', upper, lower)
    cx.issue('scale', rise, rise, 0.5)
    cx.issue('add', rise, lower, rise)
    updated = op('add', passive, rise)
    winding = ohms(updated)
    drop = op('mul', dt, winding)
    denominator = op('add', inductance, drop)
    amps = inverse(denominator)
    cx.release(denominator)
    cx.issue('mul', amps, drive, amps)
    heat = op('mul', amps, amps)
    cx.issue('mul', heat, drop, heat)
    cx.release(drop)
    energy = op('mul', effective, rise)
    below = op('greater', heat, energy)
    cx.release(energy)
    cx.issue('copy_if', lower, rise, below)
    above = op('lt', below, 0.5)
    cx.issue('copy_if', upper, rise, above)
    cx.release(below)
    cx.release(above)
    end = len(cx.ops)
    for engine, count in before.items():
        cx.instructions[engine] += (ROUNDS - 1) * (cx.instructions[engine] - count)

    torque = op('mul', constant, amps)
    electrical = op('sub', amps, previous)
    cx.issue('mul', electrical, inductance, electrical)
    voltage = op('mul', winding, amps)
    cx.issue('add', voltage, voltage, emf)
    cx.issue('sub', voltage, voltage, volts)
    cx.issue('mul', voltage, dt, voltage)
    cx.issue('add', electrical, electrical, voltage)
    thermal = op('sub', updated, start)
    cx.issue('mul', thermal, capacity, thermal)
    cooled = op('sub', updated, ambient)
    cx.issue('mul', cooled, loss, cooled)
    cx.issue('add', thermal, thermal, cooled)
    cx.issue('sub', thermal, thermal, heat)
    outputs = amps, updated, winding, torque, heat, electrical, thermal
    for field in outputs:
        finite(field)
    require(op('greater', winding, zero))
    width = op('sub', upper, lower)
    tolerance = op('offset', rise, 1.)
    cx.issue('scale', tolerance, tolerance, 2.**-19)
    cx.issue('sub', width, width, tolerance)
    require(op('le', width, 0.))
    for name, value in zip(BINDING.writes[:-1], outputs, strict=True):
        dest = cx.fields[name]
        cx.issue('fill', dest, dest, 0.)
        cx.issue('copy_if', dest, value, valid)
    for tile in (zero, loss, effective, passive, emf, drive, upper, lower, rise, voltage, cooled, width, tolerance,
                 *outputs):
        cx.release(tile)
    return begin, end


def build(m=None, G=1, *, nu=None):
    if m is not None:
        return m.cache((__name__, G, nu), lambda: build(G=G, nu=m.nu if nu is None else nu))
    nu = 1 if nu is None else nu
    cx = _conv.Context(G)
    for name in _FIELDS:
        cx.fields[name] = cx.temp(1, nu)
    begin, end = emit(cx, m, ())
    setup, body, commit = tuple(cx.ops[:begin]), tuple(cx.ops[begin:end]), tuple(cx.ops[end:])
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    mask = cx.temp(1, nu, nl.int32).slot
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    cx.instructions['Vector'] += 1

    @nki.jit
    def kernel(volts, speed, previous, start, dt, rated, reference, alpha, inductance, constant, ambient,
               capacity, cooling):
        slots = [nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (volts, speed, previous, start, dt, rated, reference, alpha, inductance, constant, ambient, capacity,
                  cooling)
        for idx, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=field)
        _conv.execute_ops(slots, setup)

        def iteration(index):
            _conv.execute_ops(slots, body)

        nl.fori_loop(0, ROUNDS, iteration, unroll=False)
        _conv.execute_ops(slots, commit)
        nisa.tensor_copy(dst=slots[mask], src=slots[outputs[-1]], engine=nisa.vector_engine)
        result = []
        for idx in (*outputs[:-1], mask):
            out = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(voltage, actuator_velocity, current, temperature, timestep, *, resistance, reference_temperature,
         temperature_coefficient, inductance, torque_constant, ambient, capacity, conductance):
    state = tuple(map(np.asarray, (voltage, actuator_velocity, current, temperature)))
    shape = state[0].shape
    if len(shape) != 2 or any(field.shape != shape or field.dtype != np.float32 for field in state):
        raise ValueError('expected matching float32 (env, nu) data')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite scalar timestep')
    model = (dt, resistance, reference_temperature, temperature_coefficient, inductance, torque_constant,
             ambient, capacity, conductance)
    params = [np.broadcast_to(np.broadcast_to(np.asarray(value, np.float32), shape[1:]), shape) for value in model]
    outputs = [np.empty(shape, np.float32) for _ in range(5)]
    return _Data(shape[0], np.float32, *state, *params, *outputs, np.empty(shape, bool))


def run(*args, G=1, **kwargs):
    data = bind(*args, **kwargs)
    if data.voltage.size:
        data = build(G=G, nu=data.voltage.shape[1]).simulate(data)
    return WindingResult(*(getattr(data, name) for name in BINDING.writes))
