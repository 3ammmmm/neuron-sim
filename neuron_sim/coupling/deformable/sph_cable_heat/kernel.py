"""Resident SPH to cable heat exchange with static connectivity and live geometry."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableHeat(NamedTuple):
    temperature: np.ndarray
    node_temperature: np.ndarray
    particle_heat: np.ndarray
    node_heat: np.ndarray
    sample_heat: np.ndarray
    sample_valid: np.ndarray


_PARTICLES = ('pos', 'temperature', 'heat_capacity', 'mass', 'density', 'valid')
_NODES = ('position', 'node_temperature', 'node_heat_capacity', 'node_valid')
_SAMPLES = ('fraction', 'arc_weight', 'conductance', 'edge_valid')
BINDING = Binding('sph_cable_heat', _PARTICLES + _NODES + _SAMPLES + ('smoothing_length', 'dt'), CableHeat._fields)
_HeatData = make_data_class(BINDING.reads + BINDING.writes[2:])


def _inverse(cx, value, active=None):
    safe = cx.select(active, value, 1.) if active is not None else value
    result = emit_recip(cx, safe, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    if active is not None:
        cx.release(safe)
    return result


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _state(cx, points, temperature, capacity, valid, *extra):
    active = cx.binary('copy', valid)
    for field in (points, temperature, capacity, *extra):
        magnitude = cx.binary('mask_bits', field, 0x7fffffff)
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.release(magnitude)
        for axis in range(field.shape[1]):
            cx.issue('mul', active, active, finite.cols(axis))
        cx.release(finite)
    for field in (capacity, *extra):
        positive = _positive(cx, field)
        cx.issue('mul', active, active, positive)
        cx.release(positive)
    clean = cx.binary('fill', points, 0.)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), points.cols(axis), active)
    return active, clean, cx.select(active, temperature, 0.), _inverse(cx, capacity, active)


def _interpolate(cx, field, ends, basis):
    left, right = (_conv.gather_static(cx, field, indices) for indices in ends)
    cx.issue('mul', left, left, basis[0])
    cx.issue('mul', right, right, basis[1])
    cx.issue('add', left, left, right)
    cx.release(right)
    return left


def _distribute(cx, template, amount, ends, basis):
    result = cx.binary('fill', template, 0.)
    shares = tuple(cx.binary('mul', amount, weight) for weight in basis)
    for index, pair in enumerate(zip(*ends, strict=True)):
        for node, share in zip(pair, shares, strict=True):
            target = result.rows(node, 1)
            cx.issue('add', target, target, share.rows(index, 1))
    _release(cx, *shares)
    return result


def _samples(cx, ends, nodes, position):
    fields = cx.fields
    origin, delta = (_conv.gather_static(cx, position, indices) for indices in ends)
    cx.issue('sub', delta, delta, origin)
    squared = emit_dot3(cx, delta, delta)
    enabled = _positive(cx, squared)
    safe = cx.select(enabled, squared, 1.)
    length = emit_rsqrt(cx, safe, seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
    cx.issue('mul', length, length, squared)
    _release(cx, safe, squared)
    for axis in range(3):
        cx.issue('mul', delta.cols(axis), delta.cols(axis), fields['fraction'])
    cx.issue('add', origin, origin, delta)
    cx.release(delta)
    for indices in ends:
        valid = _conv.gather_static(cx, nodes, indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
    mask = cx.binary('copy', fields['edge_valid'])
    cx.issue('mul', enabled, enabled, mask)
    cx.release(mask)
    cx.issue('mul', length, length, fields['arc_weight'])
    arc_valid = _positive(cx, fields['arc_weight'])
    cx.issue('mul', enabled, enabled, arc_valid)
    cx.release(arc_valid)
    demand = cx.binary('mul_rows', fields['conductance'], fields['dt'])
    cx.issue('mul', demand, demand, length)
    cx.release(length)
    return origin, enabled, demand


def _sum(cx, target, values):
    cx.issue('copy', target, values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', target, target, values.rows(index, 1))


def _link(cx, pos, volume, radius_inv, ones, sample, enabled, demand):
    delta = cx.binary('mul_rows', ones, sample)
    cx.issue('sub', delta, pos, delta)
    for axis in range(3):
        cx.issue('mul_rows', delta.cols(axis), delta.cols(axis), radius_inv)
    squared = emit_dot3(cx, delta, delta)
    cx.release(delta)
    cx.issue('sub', squared, ones.cols(0), squared)
    inside = _positive(cx, squared)
    factor = cx.select(inside, squared, 0.)
    _release(cx, inside, squared)
    weight = cx.binary('mul', factor)
    cx.issue('mul', weight, weight, factor)
    cx.issue('mul', weight, weight, volume)
    cx.release(factor)
    total = cx.temp(1, 1)
    _sum(cx, total, weight)
    supported = _positive(cx, total)
    cx.issue('mul', enabled, enabled, supported)
    inverse = _inverse(cx, total, supported)
    _release(cx, total, supported)
    cx.issue('mul', demand, demand, enabled)
    cx.issue('mul_rows', weight, weight, inverse)
    cx.issue('mul_rows', weight, weight, demand)
    cx.release(inverse)
    return weight


def _advance(cx, old, heat, inverse):
    updated = cx.binary('mul', heat, inverse)
    cx.issue('add', updated, updated, old)
    magnitude = cx.binary('abs', heat)
    unchanged = cx.binary('le', magnitude, 0.)
    cx.issue('copy_if', updated, old, unchanged)
    _release(cx, magnitude, unchanged, inverse)
    return updated


def emit(cx, ends):
    fields = cx.fields
    particles, pos, temp, particle_inv = _state(cx, fields['pos'], fields['temperature'], fields['heat_capacity'],
                                               fields['valid'], fields['mass'], fields['density'])
    nodes, position, node_temp, node_inv = _state(cx, *(fields[name] for name in _NODES))
    volume = cx.select(particles, fields['mass'], 0.)
    density_inv = _inverse(cx, fields['density'], particles)
    cx.issue('mul', volume, volume, density_inv)
    _release(cx, particles, density_inv)
    samples, enabled, demand = _samples(cx, ends, nodes, position)
    _release(cx, nodes, position)
    fraction = fields['fraction']
    complement = cx.binary('fill', fraction, 1.)
    cx.issue('sub', complement, complement, fraction)
    basis = complement, fraction
    sample_temp = _interpolate(cx, node_temp, ends, basis)
    cx.release(node_temp)
    ones = cx.binary('fill', pos, 1.)
    radius_inv = _inverse(cx, fields['smoothing_length'])
    load = cx.binary('fill', temp, 0.)
    links = []
    for index in range(samples.shape[0]):
        link = _link(cx, pos, volume, radius_inv, ones, samples.rows(index, 1), enabled.rows(index, 1),
                     demand.rows(index, 1))
        cx.issue('add', load, load, link)
        links.append(link)
    _release(cx, samples, pos, volume, radius_inv)
    cx.issue('mul', load, load, particle_inv)
    node_load = _distribute(cx, node_inv, demand, ends, basis)
    cx.issue('mul', node_load, node_load, node_inv)
    sample_load = _interpolate(cx, node_load, ends, basis)
    _release(cx, node_load, demand)
    particle_heat = cx.binary('fill', temp, 0.)
    sample_heat = cx.temp(*enabled.shape)
    for index, link in enumerate(links):
        combined = cx.binary('mul_rows', ones.cols(0), sample_load.rows(index, 1))
        cx.issue('add', combined, combined, load)
        limited = cx.binary('ge', combined, 1.)
        scale = _inverse(cx, combined, limited)
        _release(cx, combined, limited)
        difference = cx.binary('mul_rows', ones.cols(0), sample_temp.rows(index, 1))
        cx.issue('sub', difference, temp, difference)
        cx.issue('mul', link, link, scale)
        cx.issue('mul', link, link, difference)
        cx.issue('sub', particle_heat, particle_heat, link)
        _sum(cx, sample_heat.rows(index, 1), link)
        _release(cx, link, scale, difference)
    _release(cx, load, sample_load, sample_temp, ones, temp)
    node_heat = _distribute(cx, node_inv, sample_heat, ends, basis)
    cx.release(complement)
    flags = cx.temp(*enabled.shape, nl.int32)
    cx.issue('copy', flags, enabled)
    cx.release(enabled)
    fields.update(temperature=_advance(cx, fields['temperature'], particle_heat, particle_inv),
                  node_temperature=_advance(cx, fields['node_temperature'], node_heat, node_inv),
                  particle_heat=particle_heat, node_heat=node_heat, sample_heat=sample_heat, sample_valid=flags)


def _topology(edges, nnode):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (S,2)')
    if any(not 0 <= index < nnode for index in edges.flat):
        raise ValueError('node index out of range')
    return edges


def build(m=None, G=1, *, nparticle=1, nnode=2, edges=((0, 1),)):
    edges = _topology(edges, nnode)
    if min(nparticle, nnode, len(edges)) < 1:
        raise ValueError('nonempty particle, node and sample axes required')
    ends = tuple(tuple(map(int, column)) for column in edges.T)
    if m is not None:
        return m.cache((__name__, G, nparticle, nnode, ends),
                       lambda: build(G=G, nparticle=nparticle, nnode=nnode, edges=edges))
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nparticle if name in _PARTICLES else nnode if name in _NODES else len(edges) if name in _SAMPLES else 1
        cx.fields[name] = cx.temp(rows, 3 if name in ('pos', 'position') else 1,
                                  nl.int32 if name.endswith('valid') else nl.float32)
    emit(cx, ends)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, temperature, heat_capacity, mass, density, valid, position, node_temperature, node_heat_capacity,
               node_valid, fraction, arc_weight, conductance, edge_valid, smoothing_length, dt):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (pos, temperature, heat_capacity, mass, density, valid, position, node_temperature,
                   node_heat_capacity, node_valid, fraction, arc_weight, conductance, edge_valid, smoothing_length, dt)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name.endswith('valid') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def prepare(pos, temperature, heat_capacity, position, node_temperature, node_heat_capacity,
            edges, smoothing_length, conductance, dt, *, fraction=0.5, arc_weight=1,
            mass=1, density=1, valid=True, node_valid=True, edge_valid=True):
    """Broadcast raw fields to logical axes, without computing any exchange quantities."""
    pos = np.asarray(pos)
    position = np.asarray(position, np.float32)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (E,N,3)')
    if position.ndim != 3 or position.shape[::2] != (len(pos), 3):
        raise ValueError('expected position (E,M,3)')
    edges = _topology(edges, position.shape[1])
    particles, nodes, samples = pos.shape[:2], position.shape[:2], (len(pos), len(edges))

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    def mask(value, shape):
        array = np.broadcast_to(value, shape)
        if array.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return array

    radius = np.asarray(smoothing_length, np.float32)
    if radius.ndim or not 0 < radius < np.inf:
        raise ValueError('expected positive finite scalar smoothing_length')
    fraction, arc_weight, conductance = (field(value, samples) for value in (fraction, arc_weight, conductance))
    dt = field(dt, (len(pos),))
    for value in (fraction, arc_weight, conductance, dt):
        if any(not 0 <= entry < np.inf for entry in value.flat):
            raise ValueError('expected finite nonnegative sampling parameters and dt')
    if any(entry > 1 for entry in fraction.flat):
        raise ValueError('fraction must not exceed one')
    return _HeatData(len(pos), pos.dtype, pos, field(temperature, particles), field(heat_capacity, particles),
                     field(mass, particles), field(density, particles), mask(valid, particles), position,
                     field(node_temperature, nodes), field(node_heat_capacity, nodes), mask(node_valid, nodes),
                     fraction, arc_weight, conductance, mask(edge_valid, samples), field(radius, dt.shape), dt,
                     np.zeros(particles, np.float32), np.zeros(nodes, np.float32), np.zeros(samples, np.float32),
                     np.zeros(samples, bool))


def run(pos, temperature, heat_capacity, position, node_temperature, node_heat_capacity,
        edges, smoothing_length, conductance, dt, *, G=1, **options):
    data = prepare(pos, temperature, heat_capacity, position, node_temperature, node_heat_capacity,
                   edges, smoothing_length, conductance, dt, **options)
    if data.pos.size and len(edges):
        data = build(G=G, nparticle=data.pos.shape[1], nnode=data.position.shape[1], edges=edges).simulate(data)
    return CableHeat(*(getattr(data, name) for name in BINDING.writes))
