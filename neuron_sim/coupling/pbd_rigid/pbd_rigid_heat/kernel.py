"""Implicit exchange between dynamic material points and rigid heat reservoirs."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pbd_rigid_heat', (
    'timestep', 'temperature', 'capacity', 'fixed', 'valid', 'body_temperature', 'body_capacity',
    'body_fixed', 'body_valid', 'bindings', 'weights', 'body_id', 'resistance', 'constraint_valid',
), ('temperature', 'body_temperature', 'material_temperature', 'heat', 'node_heat', 'body_heat',
    'fixed_heat', 'body_fixed_heat', 'active'))
RigidHeat = namedtuple('RigidHeat', BINDING.writes)
_MASKS = ('fixed', 'valid', 'body_fixed', 'body_valid', 'constraint_valid')


def _sum(cx, source):
    result = cx.temp(source.shape[0], 1)
    cx.issue('sum_cols', result, source)
    cx.release(source)
    return result


def _sum_links(cx, source):
    links, width = source.shape
    result = cx.temp(1, width)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, result, width, 1, 1, 0),
                  _chol._pattern(cx, source, width, links, 1, width), None)
    cx.release(source)
    return result


def _incidence(cx, ids, valid, weights, active):
    links, width = ids.shape[0], valid.shape[1]
    incidence = cx.temp(links, width)
    invalid = cx.binary('le', valid, 0.)
    zero = cx.binary('fill', active, 0.)
    for endpoint in range(width):
        match = cx.binary('ge', ids, endpoint)
        upper = cx.binary('le', ids, endpoint)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        hit = cx.temp(links, 1)
        cx.issue('sum_cols', hit, match)
        blocked = cx.binary('mul_rows', hit, invalid.cols(endpoint))
        cx.issue('copy_if', active, zero, blocked)
        cx.release(blocked)
        cx.release(hit)
        column = incidence.cols(endpoint)
        if weights is None:
            cx.issue('scale', column, match, -1.)
        else:
            values = cx.select(match, weights, 0.)
            cx.issue('sum_cols', column, values)
            cx.release(values)
        cx.release(match)
    cx.release(invalid)
    cx.release(zero)
    return incidence


def _project(cx, prefix, incidence, active):
    fields = cx.fields
    for endpoint in range(incidence.shape[1]):
        column = incidence.cols(endpoint)
        masked = cx.select(active, column, 0.)
        cx.issue('copy', column, masked)
        cx.release(masked)
    count = _sum_links(cx, cx.binary('abs', incidence))
    zero = cx.binary('fill', count, 0.)
    selected = cx.binary('greater', count, zero)
    cx.release(count)
    cx.release(zero)
    initial = cx.select(selected, fields[prefix + 'temperature'], 0.)
    projected = _sum(cx, cx.binary('mul_rows', incidence, initial))
    cx.release(initial)
    free = cx.binary('le', fields[prefix + 'fixed'], 0.)
    cx.issue('mul', free, free, selected)
    cx.release(selected)
    inverse = emit_recip_or(cx, fields[prefix + 'capacity'], free, 0.)
    cx.release(free)
    return projected, inverse


def _solve(cx, sides, active, heat):
    links = heat.shape[0]
    matrix = cx.temp(links, links)
    for side, (incidence, inverse) in enumerate(sides):
        scaled = cx.binary('mul_rows', incidence, inverse)
        for link in range(links):
            product = cx.binary('mul_rows', scaled, incidence.rows(link, 1))
            column = matrix.cols(link)
            if side:
                total = _sum(cx, product)
                cx.issue('add', column, column, total)
                cx.release(total)
            else:
                cx.issue('sum_cols', column, product)
                cx.release(product)
        cx.release(scaled)
    rate = emit_recip(cx, cx.fields['timestep'])
    resistance = cx.select(active, cx.fields['resistance'], 0.)
    diagonal = cx.binary('mul_rows', resistance, rate)
    cx.release(resistance)
    cx.release(rate)
    safe = cx.select(active, diagonal, 1.)
    cx.release(diagonal)
    for link in range(links):
        pivot = matrix.rows(link, 1).cols(link)
        cx.issue('add', pivot, pivot, safe.rows(link, 1))
    cx.release(safe)
    pivots, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, pivots, heat)
    for tile in (failed, pivots, matrix):
        cx.release(tile)


def _commit(cx, prefix, incidence, inverse, heat):
    fields = cx.fields
    links, width = incidence.shape
    products = cx.temp(links, width)
    pattern = _chol._pattern(cx, products, links, width, width, 1)
    _chol._binary(cx, 'broadcast_mul', pattern, _chol._pattern(cx, incidence, links, width, width, 1),
                  _chol._pattern(cx, heat, links, width, 1, 0))
    gain = _sum_links(cx, products)
    zero = cx.binary('fill', gain, 0.)
    cx.issue('sub', gain, zero, gain)
    held = fields[prefix + 'fixed']
    fields[prefix + 'fixed_heat'] = cx.select(held, gain, 0.)
    stored = cx.select(held, zero, gain)
    fields['body_heat' if prefix else 'node_heat'] = stored
    delta = cx.binary('mul', stored, inverse)
    magnitude = cx.binary('abs', stored)
    change = cx.binary('greater', magnitude, zero)
    initial = fields[prefix + 'temperature']
    updated = cx.binary('add', initial, delta)
    fields[prefix + 'temperature'] = cx.select(change, updated, initial)
    for tile in (gain, zero, delta, magnitude, change, updated, incidence, inverse):
        cx.release(tile)


def emit(cx, model, constants):
    """Build D, solve (R/dt + D M D.T) q = D T, then post -D.T q."""
    fields = cx.fields
    active = cx.binary('copy', fields['constraint_valid'])
    nodes = _incidence(cx, fields['bindings'], fields['valid'], fields['weights'], active)
    bodies = _incidence(cx, fields['body_id'], fields['body_valid'], None, active)
    fields['active'] = cx.temp(*active.shape, nl.int32)
    cx.issue('copy', fields['active'], active)
    material, node_inverse = _project(cx, '', nodes, active)
    fields['material_temperature'] = material
    heat, body_inverse = _project(cx, 'body_', bodies, active)
    cx.issue('add', heat, heat, material)
    fields['heat'] = heat
    _solve(cx, ((nodes, node_inverse), (bodies, body_inverse)), active, heat)
    cx.release(active)
    _commit(cx, '', nodes, node_inverse, heat)
    _commit(cx, 'body_', bodies, body_inverse, heat)


def build(m, G=1):
    """Specialize only (node count, body count, link count, binding width)."""
    nodes, bodies, links, width = m
    if min(m) < 1:
        raise ValueError('expected positive tile dimensions')
    cx = _conv.Context(G)
    sizes = [(1, 1)] + [(1, nodes)] * 4 + [(1, bodies)] * 4 + [(links, width)] * 2 + [(links, 1)] * 3
    integers = (*_MASKS, 'bindings', 'body_id')
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m, ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(destinations)

    @nki.jit
    def kernel(timestep, temperature, capacity, fixed, valid, body_temperature, body_capacity, body_fixed,
               body_valid, bindings, weights, body_id, resistance, constraint_valid):
        args = (timestep, temperature, capacity, fixed, valid, body_temperature, body_capacity, body_fixed,
                body_valid, bindings, weights, body_id, resistance, constraint_valid)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _chol.execute_ops(slots, ops)
        outputs = []
        for slot in destinations:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], dtypes)


def frame(timestep, temperature, capacity, fixed, valid, body_temperature, body_capacity, body_fixed,
          body_valid, bindings, weights, body_id, resistance, constraint_valid):
    """Pack validated inputs, broadcasting only shared raw parameters."""
    data = SimpleNamespace(**locals())
    count, nodes = temperature.shape
    bodies = body_temperature.shape[1]
    links, width = bindings.shape
    if not width or body_id.shape != (links,) or np.asarray(timestep).ndim or not 0 < timestep < float('inf'):
        raise ValueError('expected positive timestep, nonempty bindings and one body per link')
    data.nenv = count
    data.timestep = np.full(count, timestep, np.float32)
    for name, size in (('bindings', nodes), ('body_id', bodies)):
        indices = getattr(data, name)
        if indices.dtype.kind not in 'iu' or any(not 0 <= index < size for index in indices.flat):
            raise ValueError('expected in-range integer indices')
        setattr(data, name, np.broadcast_to(indices, (count, *indices.shape)))
    tails = [(nodes,)] * 4 + [(bodies,)] * 4 + [(links, width)] * 2 + [(links,)] * 3
    for name, tail in zip(BINDING.reads[1:], tails, strict=True):
        field = getattr(data, name)
        if field.shape != (count, *tail):
            raise ValueError(f'bad shape for {name}')
        if name not in ('bindings', 'body_id') and field.dtype != (np.bool_ if name in _MASKS else np.float32):
            raise TypeError('expected float32 fields and boolean masks')
    return (nodes, bodies, links, width), data


def pbd_rigid_heat(*args, **kwargs):
    """Run the float32 batch through the NKI simulator."""
    model, data = frame(*args, **kwargs)
    nodes, bodies, links, _ = model
    if not links or not data.nenv:
        empty = np.empty((data.nenv, links), np.float32)
        return RigidHeat(data.temperature.copy(), data.body_temperature.copy(), empty, empty.copy(),
                         *(np.zeros((data.nenv, size), np.float32) for size in (nodes, bodies, nodes, bodies)),
                         np.empty_like(empty, dtype=bool))
    kernel = build(model)
    batches = [kernel.simulate_batch(*batch) for batch in kernel.batches(data)]
    fields = [np.concatenate(parts).reshape(-1, parts[0].shape[2] * parts[0].shape[3])[:data.nenv]
              for parts in zip(*batches, strict=True)]
    return RigidHeat(*fields[:-1], fields[-1].astype(bool))
