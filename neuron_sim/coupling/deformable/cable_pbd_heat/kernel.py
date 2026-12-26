"""One simultaneous heat exchange between current cable arcs and PBD faces."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class Nodes(NamedTuple):
    temperature: np.ndarray
    capacity: np.ndarray
    fixed: np.ndarray


class Side(NamedTuple):
    temperature: np.ndarray
    heat: np.ndarray
    fixed_heat: np.ndarray


class CablePbdHeat(NamedTuple):
    coverage: np.ndarray
    length: np.ndarray
    endpoint_weights: np.ndarray
    cable_temperature: np.ndarray
    pbd_temperature: np.ndarray
    heat: np.ndarray
    cable: Side
    pbd: Side


BINDING = Binding(
    'cable_pbd_heat',
    ('position', 'cable_temp', 'cable_capacity', 'cable_fixed', 'pbd_temp', 'pbd_capacity', 'pbd_fixed',
     'intervals', 'weights', 'resistance', 'dt', 'edge_valid', 'contact_valid'),
    (*CablePbdHeat._fields[:6], 'cable_temp', 'cable_heat', 'cable_fixed_heat',
     'pbd_temp', 'pbd_heat', 'pbd_fixed_heat'),
)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


def _positive_inverse(cx, value):
    positive = cx.binary('mask_bits', value, 0x7fffffff)
    inverse = emit_recip_or(cx, value, positive, 0.)
    cx.release(positive)
    return inverse


def _arcs(cx, edges):
    position = cx.fields['position']
    starts, ends = zip(*edges, strict=True)
    delta = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    size, defined = _unit_and_length(cx, delta)
    cx.release(delta)
    cx.release(defined)
    arc = cx.temp(len(edges) + 1, 1)
    cx.issue('fill', arc.rows(0, 1), arc.rows(0, 1), 0.)
    for index in range(len(edges)):
        cx.issue('add', arc.rows(index + 1, 1), arc.rows(index, 1), size.rows(index, 1))
    cx.release(size)
    span = cx.binary('sub', arc.rows(1, len(edges)), arc.rows(0, len(edges)))
    inverse = _positive_inverse(cx, span)
    cx.release(span)
    return arc, inverse


def _integrate(cx, edges, ones):
    fields = cx.fields
    arc, inverse = _arcs(cx, edges)
    bounds = fields['intervals']
    first, last = bounds.cols(0), bounds.cols(1)
    reverse = cx.binary('greater', first, last)
    lower = cx.select(reverse, last, first)
    upper = cx.select(reverse, first, last)
    cx.release(reverse)
    coverage = fields['coverage'] = cx.temp(ones.shape[0], len(edges))
    basis = fields['endpoint_weights'] = cx.temp(ones.shape[0], 2 * len(edges))
    length = fields['length'] = cx.binary('fill', ones, 0.)
    for index in range(len(edges)):
        start = cx.binary('mul_rows', ones, arc.rows(index, 1))
        end = cx.binary('mul_rows', ones, arc.rows(index + 1, 1))
        clip = cx.binary('greater', lower, start)
        left = cx.select(clip, lower, start)
        cx.issue('greater', clip, end, upper)
        cx.issue('copy_if', end, upper, clip)
        cx.issue('greater', clip, end, left)
        enabled = cx.select(fields['contact_valid'], clip, 0.)
        cx.release(clip)
        valid = cx.select(fields['edge_valid'].rows(index, 1), ones.rows(0, 1), 0.)
        cx.issue('mul_rows', enabled, enabled, valid)
        cx.release(valid)
        cx.issue('sub', end, end, left)
        width = coverage.cols(index)
        cx.issue('fill', width, width, 0.)
        cx.issue('copy_if', width, end, enabled)
        cx.issue('add', length, length, width)
        cx.issue('sub', left, left, start)
        cx.issue('scale', end, width, .5)
        cx.issue('add', left, left, end)
        ratio = basis.cols(2 * index + 1)
        cx.issue('fill', ratio, ratio, 0.)
        cx.issue('copy_if', ratio, left, enabled)
        cx.issue('mul_rows', ratio, ratio, inverse.rows(index, 1))
        for tile in (start, end, left, enabled):
            cx.release(tile)
    for tile in (arc, inverse, lower, upper):
        cx.release(tile)
    normalization = _positive_inverse(cx, length)
    for index in range(len(edges)):
        fraction = cx.binary('mul', coverage.cols(index), normalization)
        first, last = basis.cols(2 * index), basis.cols(2 * index + 1)
        cx.issue('sub', first, ones, last)
        cx.issue('mul', first, first, fraction)
        cx.issue('mul', last, last, fraction)
        cx.release(fraction)
    cx.release(normalization)


def _sample(cx, edges, faces, ones):
    fields = cx.fields
    active = cx.binary('mask_bits', fields['length'], 0x7fffffff)
    origin = _conv.gather_static(cx, fields['pbd_temp'], [face[0] for face in faces])
    offset = cx.binary('fill', ones, 0.)
    for corner in (1, 2):
        delta = _conv.gather_static(cx, fields['pbd_temp'], [face[corner] for face in faces])
        cx.issue('sub', delta, delta, origin)
        cx.issue('mul', delta, delta, fields['weights'].cols(corner))
        cx.issue('add', offset, offset, delta)
        cx.release(delta)
    cx.issue('add', offset, offset, origin)
    point = fields['pbd_temperature'] = cx.select(active, offset, 0.)
    cx.release(offset)
    cx.release(origin)
    wire = fields['cable_temperature'] = cx.binary('fill', ones, 0.)
    gap = cx.binary('fill', ones, 0.)
    for index, edge in enumerate(edges):
        for corner, node in enumerate(edge):
            weight = fields['endpoint_weights'].cols(2 * index + corner)
            temp = fields['cable_temp'].rows(node, 1)
            term = cx.binary('mul_rows', weight, temp)
            cx.issue('add', wire, wire, term)
            cx.issue('mul_rows', term, ones, temp)
            cx.issue('sub', term, term, point)
            cx.issue('mul', term, term, weight)
            cx.issue('add', gap, gap, term)
            cx.release(term)
    conductance = emit_recip_or(cx, fields['resistance'], active, 0.)
    heat = fields['heat'] = cx.binary('mul_rows', fields['length'], fields['dt'])
    cx.issue('mul', heat, heat, conductance)
    cx.issue('mul', heat, heat, gap)
    cx.release(conductance)
    cx.release(gap)
    return active


def _settle(cx, side, heat):
    fields = cx.fields
    fixed = fields[side + '_fixed']
    old = fields[side + '_temp']
    free = cx.binary('lt', fixed, 1.)
    change = emit_recip_or(cx, fields[side + '_capacity'], free, 0.)
    cx.issue('mul', change, change, heat)
    cx.issue('add', change, old, change)
    moving = cx.binary('mask_bits', heat, 0x7fffffff)
    cx.issue('copy_if', change, old, fixed)
    fields[side + '_temp'] = cx.select(moving, change, old)
    fields[side + '_heat'] = heat
    reaction = cx.binary('neg', heat)
    fields[side + '_fixed_heat'] = cx.select(fixed, reaction, 0.)
    for tile in (free, change, moving, reaction):
        cx.release(tile)


def _cable_heat(cx, edges, contacts):
    fields = cx.fields
    cable = cx.binary('fill', fields['cable_temp'], 0.)
    for index, edge in enumerate(edges):
        for corner, node in enumerate(edge):
            term = cx.binary('mul', fields['heat'], fields['endpoint_weights'].cols(2 * index + corner))
            total = term.rows(0, 1)
            for row in range(1, contacts):
                cx.issue('add', total, total, term.rows(row, 1))
            dest = cable.rows(node, 1)
            cx.issue('sub', dest, dest, total)
            cx.release(term)
    return cable


def emit(cx, edges, faces):
    """Integrate all contacts in parallel; settle only after both sides have sampled."""
    fields = cx.fields
    ones = cx.binary('fill', fields['resistance'], 1.)
    _integrate(cx, edges, ones)
    active = _sample(cx, edges, faces, ones)
    cx.release(ones)
    cable = _cable_heat(cx, edges, len(faces))
    pbd = cx.binary('fill', fields['pbd_temp'], 0.)
    shares = cx.temp(len(faces), 3)
    for corner in range(3):
        share = cx.select(active, fields['weights'].cols(corner), 0.)
        cx.issue('mul', shares.cols(corner), share, fields['heat'])
        cx.release(share)
    for row, face in enumerate(faces):
        for corner, node in enumerate(face):
            dest = pbd.rows(node, 1)
            cx.issue('add', dest, dest, shares.rows(row, 1).cols(corner))
    cx.release(shares)
    cx.release(active)
    _settle(cx, 'cable', cable)
    _settle(cx, 'pbd', pbd)


def build(ncable, npbd, edges, faces, G=1):
    """Specialize only the two node counts, static connectivity and group width."""
    for table, width, count in ((edges, 2, ncable), (faces, 3, npbd)):
        if table.ndim != 2 or table.shape[1] != width or table.dtype.kind not in 'iu' or not len(table):
            raise ValueError('expected nonempty integer edge and face tables')
        if any(index < 0 or index >= count for index in table.flat):
            raise IndexError('node index out of bounds')
    if not np.array_equal(edges[:-1, 1], edges[1:, 0]):
        raise ValueError('expected a continuous directed cable path')
    cx = _conv.Context(G)
    contacts = len(faces)
    sizes = ((ncable, 3), *((ncable, 1),) * 3, *((npbd, 1),) * 3, (contacts, 2), (contacts, 3),
             (contacts, 1), (1, 1), (len(edges), 1), (contacts, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name.endswith(('_valid', '_fixed')) else nl.float32)
    emit(cx, edges.tolist(), faces.tolist())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, cable_temp, cable_capacity, cable_fixed, pbd_temp, pbd_capacity, pbd_fixed,
               intervals, weights, resistance, dt, edge_valid, contact_valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, cable_temp, cable_capacity, cable_fixed, pbd_temp, pbd_capacity,
                                        pbd_fixed, intervals, weights, resistance, dt, edge_valid, contact_valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                          for dtype in dtypes[:len(sizes)]))


def prepare(position, edges, cable, pbd, faces, intervals, weights, resistance, dt,
            *, edge_valid=True, contact_valid=True):
    count, contacts, segments = len(position), len(faces), len(edges)
    shape = (count, contacts)
    if (position.shape != (*cable.temperature.shape, 3) or intervals.shape != (*shape, 2)
            or weights.shape != (*shape, 3)):
        raise ValueError('invalid position, interval or weight shape')
    for nodes in (cable, pbd):
        if any(field.shape != (count, nodes.temperature.shape[1]) for field in nodes):
            raise ValueError('expected matching (E,N) node arrays')
    edge_valid = np.broadcast_to(edge_valid, (count, segments))
    contact_valid = np.broadcast_to(contact_valid, shape)
    if any(mask.dtype != np.bool_ for mask in (edge_valid, contact_valid, cable.fixed, pbd.fixed)):
        raise TypeError('expected boolean masks')
    if any(field.dtype != np.float32 for field in (position, intervals, weights, *cable[:2], *pbd[:2])):
        raise TypeError('expected float32 state')
    resistance = np.broadcast_to(np.asarray(resistance, np.float32), shape)
    dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    if not np.isfinite(position).all() or any(not 0 <= value < np.inf for value in dt):
        raise ValueError('expected finite positions and finite nonnegative dt')
    for temp, capacity, fixed in (cable, pbd):
        if not np.isfinite(temp).all() or not np.isfinite(capacity).all() or (capacity < 0).any() or (
                (capacity == 0) & ~fixed).any():
            raise ValueError('expected finite node state and positive free capacities')
    if not np.isfinite(intervals[contact_valid]).all() or any(
            not 0 < value < np.inf for value in resistance[contact_valid]):
        raise ValueError('expected finite active intervals and positive resistance')
    for bary in weights[contact_valid]:
        if not all(0 <= value <= 1 for value in bary) or abs(sum(bary) - 1) > 3 * np.finfo(np.float32).eps:
            raise ValueError('invalid barycentric weights')
    return _Data(count, np.float32, position, *cable, *pbd, intervals, weights, resistance, dt,
                 edge_valid, contact_valid,
                 np.empty((*shape, segments), np.float32), np.empty(shape, np.float32),
                 np.empty((*shape, segments, 2), np.float32), *(np.empty(shape, np.float32) for _ in range(3)),
                 *(np.empty_like(nodes.temperature) for nodes in (cable, pbd) for _ in range(2)))


def unpack(data):
    outputs = tuple(getattr(data, name) for name in BINDING.writes)
    return CablePbdHeat(*outputs[:6], Side(*outputs[6:9]), Side(*outputs[9:]))


def run(position, edges, cable, pbd, faces, intervals, weights, resistance, dt, *, edge_valid=True, contact_valid=True):
    data = prepare(position, edges, cable, pbd, faces, intervals, weights, resistance, dt,
                   edge_valid=edge_valid, contact_valid=contact_valid)
    kernel = build(position.shape[1], pbd.temperature.shape[1], edges, faces)
    return unpack(kernel.simulate(data))
