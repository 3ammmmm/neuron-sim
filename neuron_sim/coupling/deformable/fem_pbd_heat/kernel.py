"""Runtime tetrahedron and particle bindings for conservative heat exchange."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class FemPbdHeat(NamedTuple):
    fem_temperature: np.ndarray
    pbd_temperature: np.ndarray
    fem_heat: np.ndarray
    pbd_heat: np.ndarray
    fem_fixed_heat: np.ndarray
    pbd_fixed_heat: np.ndarray
    fem_anchor: np.ndarray
    pbd_anchor: np.ndarray
    heat: np.ndarray
    active: np.ndarray


BINDING = Binding('fem_pbd_heat', (
    'timestep', 'fem_temperature', 'fem_capacity', 'pbd_temperature', 'pbd_capacity', 'tets', 'tet_valid',
    'owner', 'fem_weights', 'particles', 'pbd_weights', 'resistance', 'connection_valid', 'fem_fixed',
    'pbd_fixed', 'fem_heat_limit', 'pbd_heat_limit'), FemPbdHeat._fields)
_Data = make_data_class((*BINDING.reads, *BINDING.writes[2:]))
_INTEGER = {'tets', 'owner', 'particles', 'tet_valid', 'connection_valid', 'fem_fixed', 'pbd_fixed'}


def _equal(cx, indices, index):
    mask = cx.binary('ge', indices, index)
    upper = cx.binary('le', indices, index)
    cx.issue('mul', mask, mask, upper)
    cx.release(upper)
    return mask


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    for slot in range(width):
        cx.issue('copy', result.cols(slot), column)
    return result


def _bindings(cx):
    fields = cx.fields
    owner = fields['owner']
    valid = cx.binary('fill', owner, 0.)
    cells = []
    for cell in range(fields['tets'].shape[0]):
        match = _equal(cx, owner, cell)
        enabled = cx.binary('copy', fields['tet_valid'].rows(cell, 1))
        cx.issue('mul_rows', match, match, enabled)
        cx.issue('add', valid, valid, match)
        cells.append(_expand(cx, match, 4))
        cx.release(enabled)
        cx.release(match)
    active = cx.temp(*owner.shape, nl.int32)
    cx.issue('fill', active, active, 0)
    cx.issue('copy_if', active, fields['connection_valid'], valid)
    cx.release(valid)
    fields['active'] = active
    return cells


def _support(cx, side, cells):
    fields = cx.fields
    temperature = fields[side + '_temperature']
    raw = fields[side + '_weights']
    count, width = raw.shape
    enabled = _expand(cx, fields['active'], width)
    weights = cx.select(enabled, raw, 0.)
    cx.release(enabled)
    samples = cx.binary('fill', raw, 0.)
    columns = []
    for node in range(temperature.shape[0]):
        if side == 'fem':
            matches = _equal(cx, fields['tets'], node)
            mask = cx.binary('fill', raw, 0.)
            for cell, links in enumerate(cells):
                part = cx.binary('mul_rows', links, matches.rows(cell, 1))
                cx.issue('add', mask, mask, part)
                cx.release(part)
            cx.release(matches)
        else:
            mask = _equal(cx, fields['particles'], node)
        cx.issue('mul', mask, mask, weights)
        column = cx.temp(count, 1)
        cx.issue('sum_cols', column, mask)
        columns.append(column)
        value = _expand(cx, temperature.rows(node, 1), width)
        cx.issue('mul_rows', mask, mask, value)
        cx.issue('add', samples, samples, mask)
        cx.release(value)
        cx.release(mask)
    anchor = cx.binary('copy', samples.cols(0))
    for slot in range(1, width):
        cx.issue('add', anchor, anchor, samples.cols(slot))
    fields[side + '_anchor'] = anchor
    cx.release(samples)
    cx.release(weights)
    return columns


def _scatter(cx, columns, flux, *, outgoing=False):
    result = cx.temp(len(columns), 1)
    cx.issue('fill', result, result, 0.)
    for node, weights in enumerate(columns):
        terms = cx.binary('mul', weights, flux)
        total = result.rows(node, 1)
        for link in range(flux.shape[0]):
            cx.issue('sub' if outgoing else 'add', total, total, terms.rows(link, 1))
        cx.release(terms)
    return result


def emit(cx):
    """Emit all three incidence reductions against the same resident weights."""
    fields = cx.fields
    cells = _bindings(cx)
    supports = {side: _support(cx, side, cells) for side in ('fem', 'pbd')}
    for cell in cells:
        cx.release(cell)
    active = fields['active']
    ones = cx.binary('fill', active, 1.)
    dt = cx.binary('mul_rows', ones, fields['timestep'])
    resistance = cx.select(active, fields['resistance'], 1.)
    raw_rate = emit_div(cx, dt, resistance)
    rate = cx.select(active, raw_rate, 0.)
    cx.release(raw_rate)
    cx.release(dt)
    cx.release(resistance)
    scale = cx.binary('fill', rate, 0.)
    capacities = {}
    for side, columns in supports.items():
        load = _scatter(cx, columns, rate)
        capacity = fields[side + '_capacity']
        free = cx.binary('lt', fields[side + '_fixed'], 1)
        zero = cx.binary('fill', capacity, 0.)
        positive = cx.binary('greater', capacity, zero)
        cx.release(zero)
        cx.issue('mul', free, free, positive)
        safe = cx.select(free, capacity, 1.)
        capacities[side] = free, safe
        response = emit_div(cx, load, safe)
        cx.issue('mul', response, response, free)
        for node, weights in enumerate(columns):
            term = cx.binary('mul_rows', weights, response.rows(node, 1))
            cx.issue('add', scale, scale, term)
            cx.release(term)
        cx.release(response)
        cx.release(load)
        cx.release(positive)
    below = cx.binary('lt', scale, 1.)
    cx.issue('copy_if', scale, ones, below)
    cx.release(below)
    delta = cx.binary('sub', fields['fem_anchor'], fields['pbd_anchor'])
    requested = emit_div(cx, rate, scale)
    cx.issue('mul', requested, requested, delta)
    for tile in (rate, scale, delta):
        cx.release(tile)
    magnitude = cx.binary('abs', requested)
    factor = cx.binary('copy', ones)
    for side, columns in supports.items():
        demand = _scatter(cx, columns, magnitude)
        limit = fields[side + '_heat_limit']
        tight = cx.binary('greater', demand, limit)
        numerator = cx.select(tight, limit, 1.)
        denominator = cx.select(tight, demand, 1.)
        ratio = emit_div(cx, numerator, denominator)
        for node, weights in enumerate(columns):
            bound = cx.binary('mul_rows', ones, ratio.rows(node, 1))
            unused = cx.binary('le', weights, 0.)
            cx.issue('copy_if', bound, ones, unused)
            smaller = cx.binary('greater', factor, bound)
            cx.issue('copy_if', factor, bound, smaller)
            cx.release(smaller)
            cx.release(bound)
            cx.release(unused)
        for tile in (demand, tight, numerator, denominator, ratio):
            cx.release(tile)
    heat = cx.binary('mul', requested, factor)
    fields['heat'] = heat
    for side, columns in supports.items():
        incoming = _scatter(cx, columns, heat, outgoing=side == 'fem')
        fields[side + '_heat'] = incoming
        negative = cx.binary('neg', incoming)
        fields[side + '_fixed_heat'] = cx.select(fields[side + '_fixed'], negative, 0.)
        free, safe = capacities[side]
        change = emit_div(cx, incoming, safe)
        initial = fields[side + '_temperature']
        updated = cx.binary('add', initial, change)
        nonzero = cx.binary('mask_bits', incoming, 0x7fffffff)
        moving = cx.select(nonzero, free, 0.)
        fields[side + '_temperature'] = cx.select(moving, updated, initial)
        for tile in (*columns, negative, free, safe, change, updated, nonzero, moving):
            cx.release(tile)
    for tile in (ones, requested, magnitude, factor):
        cx.release(tile)


def _shapes(model):
    fem, pbd, cells, links, width = model
    return ((1, 1), (fem, 1), (fem, 1), (pbd, 1), (pbd, 1), (cells, 4), (cells, 1), (links, 1),
            (links, 4), (links, width), (links, width), (links, 1), (links, 1), (fem, 1), (pbd, 1),
            (fem, 1), (pbd, 1))


def build(m, G=1):
    """Specialize only (FEM nodes, PBD nodes, tetrahedra, links, particle slots)."""
    cx = _conv.Context(G)
    reads = []
    for name, (rows, width) in zip(BINDING.reads, _shapes(m), strict=True):
        tile = cx.temp(max(rows, 1), width, nl.int32 if name in _INTEGER else nl.float32)
        cx.fields[name] = tile
        if rows:
            reads.append(name)
        else:
            cx.issue('fill', tile, tile, 0)
    inputs = tuple(cx.fields[name].slot for name in reads)
    emit(cx)
    fem, pbd, _, links, _ = m
    sizes = (fem, pbd, fem, pbd, fem, pbd, links, links, links, links)
    writes = tuple(name for name, size in zip(BINDING.writes, sizes, strict=True) if size)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(timestep, fem_temperature=None, fem_capacity=None, pbd_temperature=None, pbd_capacity=None,
               tets=None, tet_valid=None, owner=None, fem_weights=None, particles=None, pbd_weights=None,
               resistance=None, connection_valid=None, fem_fixed=None, pbd_fixed=None, fem_heat_limit=None,
               pbd_heat_limit=None):
        args = (timestep, fem_temperature, fem_capacity, pbd_temperature, pbd_capacity, tets, tet_valid, owner,
                fem_weights, particles, pbd_weights, resistance, connection_valid, fem_fixed, pbd_fixed,
                fem_heat_limit, pbd_heat_limit)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    kinds = tuple(np.int32 if name in _INTEGER else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, tuple(shapes[index] for index in inputs), kinds, tuple(reads), writes)


def prepare(timestep, fem_temperature, fem_capacity, pbd_temperature, pbd_capacity, tets, tet_valid, owner,
            fem_weights, particles, pbd_weights, resistance, connection_valid, *, fem_fixed=False, pbd_fixed=False,
            fem_heat_limit=np.inf, pbd_heat_limit=np.inf):
    """Broadcast the batch ABI without resolving any connection on the host."""
    inputs = locals()
    if any(array.dtype != np.float32 for array in (fem_temperature, pbd_temperature, fem_weights, pbd_weights)):
        raise TypeError('expected float32 temperatures and weights')
    nenv, fem = fem_temperature.shape
    pbd = pbd_temperature.shape[1]
    links, width = particles.shape
    if (owner.shape != (links,) or tets.shape != (len(tets), 4) or not width
            or pbd_temperature.shape != (nenv, pbd) or fem_weights.shape != (links, 4)
            or pbd_weights.shape != (nenv, links, width) or tet_valid.shape != (nenv, len(tets))
            or connection_valid.shape != (nenv, links)):
        raise ValueError('inconsistent binding shapes')
    if any(array.dtype.kind not in 'iu' for array in (owner, tets, particles)):
        raise TypeError('expected integer topology')
    if tet_valid.dtype != np.bool_ or connection_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    for indices, size in ((tets, fem), (particles, pbd)):
        if (indices < 0).any() or (indices >= size).any():
            raise IndexError('node index out of bounds')
    model = fem, pbd, len(tets), links, width
    fields = {}
    for name, (rows, cols) in zip(BINDING.reads, _shapes(model), strict=True):
        shape = (nenv, rows, cols) if name in ('tets', 'particles', 'fem_weights', 'pbd_weights') else (nenv, rows)
        value = inputs[name] if name in _INTEGER else np.asarray(inputs[name], np.float32)
        if name in ('fem_fixed', 'pbd_fixed'):
            value = np.asarray(value, bool)
        if name == 'timestep':
            value = np.broadcast_to(value, (nenv,))[:, None]
        fields[name] = np.broadcast_to(value, shape)
    for name, size in zip(BINDING.writes[2:], (fem, pbd, fem, pbd, links, links, links, links), strict=True):
        fields[name] = np.empty((nenv, size), bool if name == 'active' else np.float32)
    return model, _Data(nenv, np.float32, **fields)


def fem_pbd_heat(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    result = build(model).simulate(data)
    return FemPbdHeat(*(getattr(result, name) for name in BINDING.writes))
