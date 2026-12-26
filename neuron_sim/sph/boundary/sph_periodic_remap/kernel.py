"""Periodic SPH transfer and neighborhood recovery on resident NKI tiles."""

from itertools import combinations
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.sph.boundary.sph_periodic_transport.kernel import _inverse, _repeat, _wrap
from neuron_sim.sph.core.sph_topology_transfer.kernel import _execute, _Graph
from neuron_sim.sph.boundary.sph_periodic_remap.static import BINDING

_BITS = {'valid', 'target_valid', 'periodic', 'source_covered', 'unallocated', 'committed', 'neighbor_valid'}


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    for axis in range(width):
        cx.issue('copy', result.cols(axis), column)
    return result


def _support(cx, first, second, active, enabled, periodic, radius2, inv_radius2):
    op = cx.binary
    rows, cols = first.shape[0], second.shape[0]
    count = rows * cols
    left = tuple(index // cols for index in range(count))
    right = tuple(range(cols)) * rows

    def pairs(kind, start, end):
        return op(kind, conv.gather_static(cx, start, left), conv.gather_static(cx, end, right))

    delta = pairs('sub', first, second)
    width = _repeat(cx, cx.fields['box_size'], count)
    shift = op('greater', op('abs', delta), op('scale', width, .5))
    signed = cx.select(op('lt', delta, 0.), op('neg', width), width)
    delta = op('sub', delta, cx.select(op('mul_rows', shift, periodic), signed, 0.))
    squares = op('mul', delta)
    distance = op('add', op('add', squares.cols(0), squares.cols(1)), squares.cols(2))
    limit = _repeat(cx, radius2, count)
    edge = op('mul', pairs('mul', active, enabled), op('greater', limit, distance))
    base = cx.select(edge, op('mul_rows', op('sub', limit, distance), inv_radius2), 0.)
    return edge, cx.select(_expand(cx, edge, 3), delta, 0.), op('mul', op('mul', base), base)


def _ranks(graph, ids):
    """Stable per-environment ranks of signed high words and unsigned low words."""
    rows = [ids.rows(index, 1) for index in range(ids.shape[0])]
    less, equal = graph.before, graph.equal
    negative = [less(row.cols(0), graph.constant(0, nl.int32)) for row in rows]
    terms = [[] for row in rows]
    for first, second in combinations(range(len(rows)), 2):
        left, right = rows[first], rows[second]
        low = graph.cx.select(equal(negative[first], negative[second]), less(right.cols(0), left.cols(0)),
                              negative[first])
        before = graph.cx.select(equal(left.cols(1), right.cols(1)), low, less(right.cols(1), left.cols(1)))
        terms[first].append(before)
        terms[second].append(graph.invert(before))
    return [graph.total(values) for values in terms]


def _transfer(graph, edge, kernel, valid, mass, velocity):
    cx, op = graph.cx, graph.op
    fields = cx.fields
    sources = valid.shape[0]
    targets = edge.shape[0] // sources
    ids = fields['particle_id']
    identity = cx.temp(sources * targets, 2, nl.int32)
    cx.issue('fill', identity, identity, -1)
    total = cx.temp(sources, 1)
    covered = cx.temp(sources, 1)
    for source in range(sources):
        start = source * targets
        for target in range(targets):
            slot = start + target
            for word in range(2):
                cx.issue('copy_if', identity.rows(slot, 1).cols(word), ids.rows(source, 1).cols(word),
                         edge.rows(slot, 1))
        cx.issue('copy', total.rows(source, 1), graph.total(kernel.rows(start + col, 1) for col in range(targets)))
        cx.issue('copy', covered.rows(source, 1), graph.any(edge.rows(start + col, 1) for col in range(targets)))
    inverse = _inverse(cx, cx.select(op('greater', total, op('fill', total, 0.)), total, 1.))
    weights = op('mul', kernel, conv.gather_static(cx, inverse, [row // targets for row in range(sources * targets)]))
    missing = op('sub', valid, covered)
    fields.update(source_id=identity, source_weight=weights, source_covered=covered, unallocated=missing)
    received = op('ge', graph.total(edge.rows(row * targets, targets) for row in range(sources)), 1.)
    fields['valid'] = received
    fields['committed'] = graph.any(received.rows(row, 1) for row in range(targets))

    amounts = cx.temp(sources, 4)
    cx.issue('copy', amounts.cols(0), mass)
    cx.issue('mul', amounts.cols(1, 3), velocity, _expand(cx, mass, 3))
    parts = []
    for source in range(sources):
        fractions = cx.temp(targets + 1, 1)
        cx.issue('copy', fractions.rows(0, targets), weights.rows(source * targets, targets))
        cx.issue('copy', fractions.rows(targets, 1), missing.rows(source, 1))
        parts.append(op('mul_rows', _expand(cx, fractions, 4), amounts.rows(source, 1)))
    ranks = _ranks(graph, ids)
    ledger = cx.temp(targets + 1, 4)
    cx.issue('fill', ledger, ledger, 0.)
    for rank in range(sources):
        masks = [graph.equal(value, graph.constant(float(rank))) for value in ranks]
        contribution = graph.total(op('mul_rows', part, _expand(cx, mask, 4))
                                   for part, mask in zip(parts, masks, strict=True))
        cx.issue('add', ledger, ledger, contribution)
    result = ledger.rows(0, targets)
    remainder = ledger.rows(targets, 1)
    new_mass = op('copy', result.cols(0))
    momentum = op('copy', result.cols(1, 3))
    inv_mass = _inverse(cx, cx.select(op('greater', new_mass, op('fill', new_mass, 0.)), new_mass, 1.))
    fields.update(mass=new_mass, momentum=momentum, vel=op('mul', momentum, _expand(cx, inv_mass, 3)),
                  unallocated_mass=op('copy', remainder.cols(0)), unallocated_momentum=op('copy', remainder.cols(1, 3)))


def emit(cx, model, constants):
    graph = _Graph(cx)
    fields, op = cx.fields, cx.binary
    valid = op('copy', fields['valid'])
    enabled = op('copy', fields['target_valid'])
    sources, targets = valid.shape[0], enabled.shape[0]
    active = cx.temp(sources + targets, 1)
    points = cx.temp(sources + targets, 3)
    for start, mask, name in ((0, valid, 'pos'), (sources, enabled, 'target_pos')):
        cx.issue('copy', active.rows(start, mask.shape[0]), mask)
        cx.issue('copy', points.rows(start, mask.shape[0]), cx.select(_expand(cx, mask, 3), fields[name], 0.))
    fields['pos'] = points
    wrapped, periodic = _wrap(cx, active)
    source, target = wrapped.rows(0, sources), wrapped.rows(sources, targets)
    radius = fields['smoothing_length']
    radius2 = op('mul', radius)
    params = periodic, radius2, _inverse(cx, radius2)
    edge, fields['displacement'], kernel = _support(cx, source, target, valid, enabled, *params)
    _transfer(graph, edge, kernel, valid, cx.select(valid, fields['mass'], 0.),
              cx.select(_expand(cx, valid, 3), fields['vel'], 0.))
    received = fields['valid']
    fields['pos'] = cx.select(_expand(cx, received, 3), target, 0.)
    neighbors, offsets, influence = _support(cx, target, target, received, received, *params)
    local = cx.temp(targets, 1)
    for index in range(targets):
        row = local.rows(index, 1)
        cx.issue('fill', row, row, float(index))
    indices = tuple(range(targets)) * targets
    fields['neighbor_id'] = cx.select(neighbors, conv.gather_static(cx, local, indices), -1.)
    fields.update(neighbor_valid=neighbors, neighbor_displacement=offsets)
    weighted = op('mul', influence, conv.gather_static(cx, fields['mass'], indices))
    density = cx.temp(targets, 1)
    for row in range(targets):
        terms = (weighted.rows(row * targets + col, 1) for col in range(targets))
        cx.issue('copy', density.rows(row, 1), graph.total(terms))
    scale = op('scale', _inverse(cx, op('mul', radius2, radius)), 315 / (64 * pi))
    fields['density'] = op('mul_rows', density, scale)
    for name in BINDING.writes:
        if name in _BITS or name == 'neighbor_id':
            value = fields[name]
            fields[name] = cx.temp(*value.shape, nl.int32)
            cx.issue('copy', fields[name], value)


def build(sources, targets, G=1):
    if min(sources, targets) < 0:
        raise ValueError('negative cloud capacity')
    sources, targets = max(1, sources), max(1, targets)
    cx = conv.Context(G)
    sizes = ((sources, 3), (sources, 3), (sources, 1), (sources, 1), (sources, 2), (targets, 3),
             (targets, 1), (1, 3), (1, 3), (1, 3), (1, 1))
    types = tuple(np.int32 if name in _BITS or name == 'particle_id' else np.float32 for name in BINDING.reads)
    for name, size, dtype in zip(BINDING.reads, sizes, types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, None, ())
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, valid, particle_id, target_pos, target_valid, origin, box_size, periodic,
               smoothing_length):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, value in enumerate((pos, vel, mass, valid, particle_id, target_pos, target_valid, origin,
                                       box_size, periodic, smoothing_length)):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(sizes)], types)


def pack(pos, vel, mass, valid, particle_id, target_pos, target_valid, origin, box_size, periodic, smoothing_length):
    valid, target_valid = np.asarray(valid, bool), np.asarray(target_valid, bool)
    if valid.ndim != 2 or target_valid.ndim != 2 or len(valid) != len(target_valid):
        raise ValueError('expected (E,S) and (E,T) masks')
    if np.asarray(pos).dtype != np.float32:
        raise TypeError('kernel requires float32 pos')
    data = SimpleNamespace(nenv=len(valid), sources=valid.shape[1], targets=target_valid.shape[1])

    def padded(array):
        if array.shape[1]:
            return array
        return np.zeros((data.nenv, 1, *array.shape[2:]), array.dtype)

    data.valid, data.target_valid = padded(valid), padded(target_valid)
    for name, value, mask in (('pos', pos, valid), ('vel', vel, valid), ('mass', mass, valid),
                              ('target_pos', target_pos, target_valid)):
        array = np.asarray(value, np.float32)
        shape = mask.shape if name == 'mass' else (*mask.shape, 3)
        if array.shape != shape or not np.isfinite(array[mask]).all():
            raise ValueError(name)
        if name == 'mass' and (array[mask] <= 0).any():
            raise ValueError(name)
        setattr(data, name, padded(array))
    ids = np.asarray(particle_id)
    if ids.dtype.kind != 'i' or ids.shape != valid.shape or (ids[valid] < 0).any():
        raise ValueError('particle_id')
    if any(len(set(row[mask])) != mask.sum() for row, mask in zip(ids, valid, strict=True)):
        raise ValueError('duplicate particle_id')
    data.particle_id = padded(np.stack((ids.astype(np.int32), (ids.astype(np.int64) >> 32).astype(np.int32)), -1))
    for name, value in (('origin', origin), ('box_size', box_size), ('periodic', periodic),
                        ('smoothing_length', smoothing_length)):
        array = np.asarray(value, bool if name == 'periodic' else np.float32)
        if array.shape != (() if name == 'smoothing_length' else (3,)) or not np.isfinite(array).all():
            raise ValueError(name)
        if name in ('box_size', 'smoothing_length') and (array <= 0).any():
            raise ValueError(name)
        setattr(data, name, np.broadcast_to(array, (data.nenv, *array.shape)))
    return data


def execute(leaf, data, launch=None):
    sources, targets = data.sources, data.targets
    pair, neighbors = (sources, targets), (targets, targets)
    tails = (pair, (*pair, 3), pair, (sources,), (sources,), (), (3,), (), (targets, 3), (targets,),
             (targets,), (targets, 3), (targets, 3), neighbors, neighbors, (*neighbors, 3), (targets,))
    results = {}
    for name, shape in zip(BINDING.writes, tails, strict=True):
        dtype = {'source_id': np.int64, 'neighbor_id': np.int32}.get(name, bool if name in _BITS else np.float32)
        results[name] = np.empty((data.nenv, *shape), dtype)
    batch = 128 * leaf.G
    for index, args in enumerate(leaf.batches(data)):
        outputs = (launch or leaf.simulate_batch)(*args)
        for name, output in zip(BINDING.writes, outputs, strict=True):
            dest = results[name][index * batch:(index + 1) * batch]
            if not dest.size:
                continue
            if name == 'source_id':
                output = (output[..., 1].astype(np.int64) << 32) | output[..., 0].astype(np.uint32)
            dest[:] = output.reshape(batch, *dest.shape[1:])[:len(dest)]
    return results


def sph_periodic_remap(pos, vel, mass, valid, particle_id, target_pos, target_valid, origin, box_size, periodic,
                       smoothing_length, *, G=1):
    data = pack(pos, vel, mass, valid, particle_id, target_pos, target_valid, origin, box_size, periodic,
                smoothing_length)
    return execute(build(data.sources, data.targets, G), data)


run = sph_periodic_remap
