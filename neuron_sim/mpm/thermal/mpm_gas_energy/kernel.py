"""Standalone float32 MPM gas step on resident particle and support tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class GasEnergy(NamedTuple):
    density: np.ndarray
    pressure_before: np.ndarray
    grid_force: np.ndarray
    work: np.ndarray
    specific_energy: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    valid: np.ndarray
    abnormal: np.ndarray


BINDING = Binding('mpm_gas_energy', ('mass', 'volume_before', 'volume_after', 'specific_energy',
                                    'specific_heat', 'gamma', 'external_heat', 'node_index',
                                    'weight_gradient', 'particle_valid', 'neighbor_valid'), GasEnergy._fields)


def _special(cx, op, dst, source, arg=None):
    cx.ops.append((op, dst.ref(), source.ref(), arg))
    cx.instructions['GpSimd' if op == 'log' else 'Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, arg = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'log':
            nisa.activation(dst=dst, data=src, op=nl.log, engine=nisa.engine.gpsimd)
        elif op == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif op == 'same_volume':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, arg), op=nl.equal,
                               engine=nisa.vector_engine)
        elif op in ('any_bad', 'sum_force'):
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.max if op == 'any_bad' else nl.add,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _require(cx, physical, op, value, bound):
    check = cx.binary(op, value, bound)
    cx.issue('mul', physical, physical, check)
    cx.release(check)


def _finite(cx, physical, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    _require(cx, physical, 'le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)


def _inverse(cx, value, physical):
    safe = cx.select(physical, value, 1.)
    inverse = emit_recip(cx, safe, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    cx.release(safe)
    return inverse


def _scatter(cx, valid, load):
    indices = cx.fields['node_index']
    gradient = cx.fields['weight_gradient']
    force = cx.fields['grid_force']
    particles, neighbors = indices.shape
    active = cx.temp(particles, neighbors)
    weights = cx.temp(particles, neighbors)
    for slot in range(neighbors):
        cx.issue('copy', active.cols(slot), valid)
        cx.issue('copy', weights.cols(slot), load)
    enabled = cx.binary('copy', cx.fields['neighbor_valid'])
    cx.issue('mul', active, active, enabled)
    cx.release(enabled)
    components = []
    for axis in range(3):
        values = cx.temp(particles, neighbors)
        for slot in range(neighbors):
            cx.issue('copy', values.cols(slot), gradient.cols(3 * slot + axis))
        contribution = cx.select(active, values, 0.)
        cx.release(values)
        cx.issue('mul', contribution, contribution, weights)
        components.append(contribution)
    cx.release(active)
    cx.release(weights)
    for node in range(force.shape[0]):
        matches = cx.temp(particles, neighbors)
        _special(cx, 'equal', matches, indices, node)
        for axis, component in enumerate(components):
            terms = cx.binary('mul', component, matches)
            _special(cx, 'sum_force', force.rows(node, 1).cols(axis), terms)
            cx.release(terms)
        cx.release(matches)
    for component in components:
        cx.release(component)


def emit(cx, model=None, constants=()):
    mass, old, new, energy, capacity, gamma, heat = (cx.fields[name] for name in BINDING.reads[:7])
    zero = cx.binary('fill', mass, 0.)
    empty = cx.temp(*mass.shape)
    _special(cx, 'equal', empty, mass, 0.)
    occupied = cx.binary('copy', cx.fields['particle_valid'])
    cx.issue('copy_if', occupied, zero, empty)
    cx.release(empty)
    exponent = cx.binary('offset', gamma, -1.)
    physical = cx.binary('greater', exponent, zero)
    for value in (mass, old, new, capacity):
        _require(cx, physical, 'greater', value, zero)
    cx.release(zero)
    _require(cx, physical, 'ge', energy, 0.)
    for value in (mass, old, new, capacity, gamma, energy, heat):
        _finite(cx, physical, value)

    inverse_old = _inverse(cx, old, physical)
    density = cx.binary('mul', mass, inverse_old)
    cx.release(inverse_old)
    before = cx.binary('mul', exponent, density)
    cx.issue('mul', before, before, energy)
    load = cx.binary('mul', old, before)
    inverse_new = _inverse(cx, new, physical)
    ratio = cx.select(physical, old, 1.)
    cx.issue('mul', ratio, ratio, inverse_new)
    power = cx.temp(*mass.shape)
    _special(cx, 'log', power, ratio)
    cx.release(ratio)
    cx.issue('mul', power, power, exponent)
    adiabatic = emit_exp(cx, power)
    cx.release(power)
    cx.issue('mul', adiabatic, adiabatic, energy)
    unchanged = cx.temp(*mass.shape)
    _special(cx, 'same_volume', unchanged, old, new.ref())
    cx.issue('copy_if', adiabatic, energy, unchanged)
    cx.release(unchanged)
    work = cx.binary('sub', adiabatic, energy)
    cx.issue('mul', work, work, mass)
    updated = _inverse(cx, mass, physical)
    cx.issue('mul', updated, updated, heat)
    cx.issue('add', updated, adiabatic, updated)
    cx.release(adiabatic)
    temperature = _inverse(cx, capacity, physical)
    cx.issue('mul', temperature, temperature, updated)
    pressure = cx.binary('mul', mass, inverse_new)
    cx.release(inverse_new)
    cx.issue('mul', pressure, pressure, exponent)
    cx.release(exponent)
    cx.issue('mul', pressure, pressure, updated)

    _require(cx, physical, 'ge', updated, 0.)
    for value in (density, before, load, work, updated, temperature, pressure):
        _finite(cx, physical, value)
    rejected = cx.binary('lt', physical, 1.)
    cx.release(physical)
    cx.issue('mul', rejected, rejected, occupied)
    bad = cx.temp(1, 1)
    _special(cx, 'any_bad', bad, rejected)
    cx.release(rejected)
    cx.issue('copy', cx.fields['abnormal'], bad)
    cx.issue('lt', bad, bad, 1.)
    valid = cx.binary('mul_rows', occupied, bad)
    cx.release(occupied)
    cx.release(bad)
    cx.issue('copy', cx.fields['valid'], valid)
    for name, value in (('density', density), ('pressure_before', before), ('work', work),
                        ('temperature', temperature), ('pressure', pressure)):
        target = cx.fields[name]
        cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, value, valid)
        cx.release(value)
    cx.issue('copy_if', energy, updated, valid)
    cx.release(updated)
    safe_load = cx.select(valid, load, 0.)
    cx.release(load)
    _scatter(cx, valid, safe_load)
    cx.release(safe_load)
    cx.release(valid)


def build(m=None, G=1, *, nparticle=None, nneighbor=None, nnode=None):
    sizes = tuple(size if size is not None else getattr(m, name, None) for name, size in
                  (('nparticle', nparticle), ('nneighbor', nneighbor), ('nnode', nnode)))
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive particle, neighbor and node counts')
    nparticle, nneighbor, nnode = sizes
    cx = _conv.Context(G)
    widths = {'node_index': nneighbor, 'neighbor_valid': nneighbor, 'weight_gradient': 3 * nneighbor}
    integers = ('node_index', 'particle_valid', 'neighbor_valid', 'valid', 'abnormal')
    for name in BINDING.reads + BINDING.writes:
        if name not in cx.fields:
            shape = (nparticle, widths.get(name, 1))
            if name == 'grid_force':
                shape = (nnode, 3)
            elif name == 'abnormal':
                shape = (1, 1)
            cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(mass, volume_before, volume_after, specific_energy, specific_heat, gamma, external_heat,
               node_index, weight_gradient, particle_valid, neighbor_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((mass, volume_before, volume_after, specific_energy, specific_heat,
                                        gamma, external_heat, node_index, weight_gradient, particle_valid,
                                        neighbor_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], inputs)


def run(mass, volume_before, volume_after, specific_energy, specific_heat, gamma, external_heat,
        node_index, weight_gradient, particle_valid, neighbor_valid, nnode):
    """Pack broadcast particle fields and simulate one step without changing host inputs."""
    if mass.dtype != np.float32:
        raise TypeError('expected float32 mass')
    nenv, nparticle = mass.shape
    fields = dict(zip(BINDING.reads, (mass, volume_before, volume_after, specific_energy, specific_heat,
                                      gamma, external_heat, node_index, weight_gradient, particle_valid,
                                      neighbor_valid), strict=True))
    for name in BINDING.reads[:7]:
        fields[name] = np.broadcast_to(np.asarray(fields[name], np.float32), mass.shape)
    program = build(nparticle=nparticle, nneighbor=node_index.shape[2], nnode=nnode)
    chunks = [program.simulate_batch(*args) for args in program.batches(SimpleNamespace(nenv=nenv, **fields))]
    results = []
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        shape = mass.shape
        if name == 'grid_force':
            shape = (nenv, nnode, 3)
        elif name == 'abnormal':
            shape = (nenv,)
        values = np.concatenate(parts)[:nenv].reshape(shape)
        results.append(values.astype(bool) if name in ('valid', 'abnormal') else values)
    result = GasEnergy(*results)
    outside = (node_index < 0) | (node_index >= nnode)
    for index in zip(*np.nonzero(outside & neighbor_valid & result.valid[..., None]), strict=True):
        if any(weight_gradient[index]):
            raise IndexError('active node index outside grid')
    return result
