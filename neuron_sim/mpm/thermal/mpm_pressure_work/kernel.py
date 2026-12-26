"""MPM pressure work, thermal feedback and node-owned force reductions."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('mpm_pressure_work',
                  ('mass', 'volume_before', 'volume_after', 'specific_energy', 'specific_heat', 'reference_volume',
                   'bulk_modulus', 'thermal_pressure_coefficient', 'node_index', 'weight_gradient', 'particle_valid',
                   'neighbor_valid', 'reference_pressure', 'reference_temperature'),
                  ('volume_change', 'pressure_before', 'work', 'specific_energy', 'temperature', 'pressure',
                   'grid_force', 'energy_before', 'energy_after', 'total_work', 'residual', 'valid', 'abnormal'))
PressureWork = namedtuple('PressureWork', BINDING.writes)


def _require_finite(cx, valid, *values):
    for value in values:
        exponent = cx.binary('mask_bits', value, 0x7f800000)
        cx.issue('lt', exponent, exponent, float('inf'))
        cx.issue('mul', valid, valid, exponent)
        cx.release(exponent)


def _pressure(cx, volume, temperature, initial):
    ratio = emit_div(cx, volume, initial)
    cx.issue('neg', ratio, ratio)
    cx.issue('offset', ratio, ratio, 1.)
    cx.issue('mul', ratio, ratio, cx.fields['bulk_modulus'])
    cx.issue('add', ratio, ratio, cx.fields['reference_pressure'])
    thermal = cx.binary('sub', temperature, cx.fields['reference_temperature'])
    cx.issue('mul', thermal, thermal, cx.fields['thermal_pressure_coefficient'])
    cx.issue('add', ratio, ratio, thermal)
    cx.release(thermal)
    return ratio


def _reduce(cx, dst, source):
    cx.ops.append(('reduce', dst.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1


def _grid(cx, valid, load):
    index, gradient = cx.fields['node_index'], cx.fields['weight_gradient']
    grid = cx.fields['grid_force']
    active = cx.temp(*index.shape)
    expanded = cx.temp(*index.shape)
    for slot in range(index.shape[1]):
        cx.issue('copy', active.cols(slot), valid)
        cx.issue('copy', expanded.cols(slot), load)
    cx.issue('mul', active, active, cx.fields['neighbor_valid'])
    components = []
    for axis in range(3):
        component = cx.temp(*index.shape)
        cx.ops.append(('gradient', component.ref(), gradient.ref(), axis))
        cx.instructions['Vector'] += 1
        safe = cx.select(active, component, 0.)
        cx.release(component)
        cx.issue('mul', safe, safe, expanded)
        components.append(safe)
    cx.release(active)
    cx.release(expanded)
    match = cx.temp(*index.shape)
    for node in range(grid.shape[0]):
        cx.ops.append(('match', match.ref(), index.ref(), node))
        cx.instructions['Vector'] += 1
        for axis, component in enumerate(components):
            terms = cx.select(match, component, 0.)
            _reduce(cx, grid.rows(node, 1).cols(axis), terms)
            cx.release(terms)
    for tile in (match, *components):
        cx.release(tile)


def emit(cx):
    fields = cx.fields
    mass, old, new, energy, heat, reference, bulk = (fields[name] for name in BINDING.reads[:7])
    magnitude = cx.binary('mask_bits', mass, 0x7fffffff)
    enabled = cx.binary('copy', fields['particle_valid'])
    occupied = cx.select(magnitude, enabled, 0.)
    cx.release(enabled)
    cx.release(magnitude)
    valid = cx.binary('copy', occupied)
    _require_finite(cx, valid, mass, old, new, reference, heat, bulk)
    zero = cx.binary('fill', mass, 0.)
    for value in (mass, old, new, reference, heat):
        positive = cx.binary('greater', value, zero)
        cx.issue('mul', valid, valid, positive)
        cx.release(positive)
    cx.release(zero)
    nonnegative = cx.binary('ge', bulk, 0.)
    cx.issue('mul', valid, valid, nonnegative)
    cx.release(nonnegative)

    capacity, initial, divisor = (cx.select(valid, value, 1.) for value in (heat, reference, mass))
    change = cx.binary('sub', new, old)
    temperature = emit_div(cx, energy, capacity)
    before = _pressure(cx, old, temperature, initial)
    cx.release(temperature)
    work = cx.binary('mul', before, change)
    cx.issue('neg', work, work)
    updated = emit_div(cx, work, divisor)
    cx.release(divisor)
    cx.issue('add', updated, updated, energy)
    temperature = emit_div(cx, updated, capacity)
    cx.release(capacity)
    after = _pressure(cx, new, temperature, initial)
    cx.release(initial)
    load = cx.binary('mul', new, after)
    start = cx.binary('mul', mass, energy)
    end = cx.binary('mul', mass, updated)
    _require_finite(cx, valid, before, work, updated, temperature, after, load, start, end)
    cx.issue('copy', fields['valid'], valid)
    cx.issue('sub', occupied, occupied, valid)
    cx.issue('copy', fields['abnormal'], occupied)
    cx.release(occupied)
    for name, value in zip(BINDING.writes[:6], (change, before, work, updated, temperature, after), strict=True):
        target = fields[name]
        if name != 'specific_energy':
            cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, value, valid)
        cx.release(value)
    for name, value in (('energy_before', start), ('energy_after', end)):
        terms = cx.select(valid, value, 0.)
        _reduce(cx, fields[name], terms)
        cx.release(terms)
        cx.release(value)
    _reduce(cx, fields['total_work'], fields['work'])
    cx.issue('sub', fields['residual'], fields['energy_after'], fields['energy_before'])
    cx.issue('sub', fields['residual'], fields['residual'], fields['total_work'])
    safe_load = cx.select(valid, load, 0.)
    cx.release(load)
    _grid(cx, valid, safe_load)
    cx.release(safe_load)
    cx.release(valid)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, source, arg = instruction
        if op == 'reduce':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, source), axis=(2, 3),
                               op=nl.add, engine=nisa.vector_engine)
        elif op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, source),
                               op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif op == 'gradient':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, source)[:, :, :, arg::3],
                             engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, nparticle=None, nneighbor=None, nnode=None):
    if m is not None:
        nparticle, nneighbor, nnode = m.nparticle, m.nneighbor, m.nnode
    if any(type(size) is not int or size < 1 for size in (nparticle, nneighbor, nnode)):
        raise ValueError('physical dimensions must be positive')
    cx = _conv.Context(G)
    tails = {'node_index': (nparticle, nneighbor), 'neighbor_valid': (nparticle, nneighbor),
             'weight_gradient': (nparticle, 3 * nneighbor), 'grid_force': (nnode, 3)}
    tails.update(dict.fromkeys(BINDING.writes[7:11], (1, 1)))
    integers = {'node_index', 'particle_valid', 'neighbor_valid', 'valid', 'abnormal'}
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        dtype = nl.int32 if name in integers else nl.float32
        cx.fields[name] = cx.temp(*tails.get(name, (nparticle, 1)), dtype=dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(results)

    @nki.jit
    def kernel(mass, volume_before, volume_after, specific_energy, specific_heat, reference_volume, bulk_modulus,
               thermal_pressure_coefficient, node_index, weight_gradient, particle_valid, neighbor_valid,
               reference_pressure, reference_temperature):
        inputs = (mass, volume_before, volume_after, specific_energy, specific_heat, reference_volume, bulk_modulus,
                  thermal_pressure_coefficient, node_index, weight_gradient, particle_valid, neighbor_valid,
                  reference_pressure, reference_temperature)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=source)
        execute_ops(slots, ops)
        outputs = []
        for num in results:
            target = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[num])
            outputs.append(target)
        return tuple(outputs)

    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('pressure work slots exceed partition capacity')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def run(mass, volume_before, volume_after, specific_energy, specific_heat, reference_volume, bulk_modulus,
        thermal_pressure_coefficient, node_index, weight_gradient, particle_valid, neighbor_valid, nnode,
        *, reference_pressure=0, reference_temperature=0, G=1):
    """Launch the raw-array simulator with the reference's scalar broadcasting and index checks."""
    if mass.dtype != np.float32 or mass.ndim != 2:
        raise TypeError('mass must be a float32 environment by particle array')
    nenv, count = mass.shape
    slots = node_index.shape[-1]
    if (node_index.shape != (*mass.shape, slots) or weight_gradient.shape != (*node_index.shape, 3)
            or neighbor_valid.shape != node_index.shape or particle_valid.shape != mass.shape or nnode < 0):
        raise ValueError('inconsistent particle or grid shapes')
    args = locals()
    data = SimpleNamespace(nenv=nenv)
    for name in BINDING.reads:
        value = args[name]
        if name not in ('node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid'):
            value = np.broadcast_to(np.asarray(value, np.float32), mass.shape)
        if not count or (not slots and value.ndim > 2):
            value = np.zeros((nenv, *(max(size, 1) for size in value.shape[1:])), value.dtype)
        setattr(data, name, value)
    program = build(G=G, nparticle=max(count, 1), nneighbor=max(slots, 1), nnode=max(nnode, 1))
    batches = [program.simulate_batch(*batch) for batch in program.batches(data)]
    outputs = []
    for num, name in enumerate(program.writes):
        tail = (nnode, 3) if name == 'grid_force' else (() if name in program.writes[7:11] else (count,))
        dtype = bool if name in ('valid', 'abnormal') else np.float32
        if not batches or 0 in tail:
            outputs.append(np.empty((nenv, *tail), dtype))
        else:
            outputs.append(np.concatenate([batch[num] for batch in batches]).reshape(-1, *tail)[:nenv].astype(dtype))
    result = PressureWork(*outputs)
    outside = (node_index < 0) | (node_index >= nnode)
    for env, particle, slot in zip(*np.nonzero(outside), strict=True):
        key = env, particle, slot
        if result.valid[env, particle] and neighbor_valid[key] and any(weight_gradient[key]):
            raise IndexError('active node index outside grid')
    return result
