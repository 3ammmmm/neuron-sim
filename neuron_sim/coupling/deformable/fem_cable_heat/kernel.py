"""Frame-entry point links and moving surface traces on a cable."""

from collections import namedtuple
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.deformable.fem_cable_heat.static import BINDING as SURFACE_BINDING
from neuron_sim.types import Binding, make_data_class


class FemCableHeat(NamedTuple):
    fem_point_temperature: np.ndarray
    cable_point_temperature: np.ndarray
    exchange_heat: np.ndarray
    fem_heat: np.ndarray
    cable_heat: np.ndarray
    fem_fixed_heat: np.ndarray
    cable_fixed_heat: np.ndarray
    boundary_heat: np.ndarray
    fem_temperature: np.ndarray
    cable_temperature: np.ndarray


BINDING = Binding('fem_cable_heat', ('fem_temperature', 'fem_capacity', 'cable_temperature', 'cable_capacity',
                                     'resistance', 'dt', 'connected', 'fem_fixed', 'cable_fixed'), FemCableHeat._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[:-2])


def _sample(cx, side, links):
    temperature = cx.fields[side + '_temperature']
    inverse = emit_recip(cx, cx.fields[side + '_capacity'])
    zero = cx.binary('fill', inverse, 0.)
    cx.issue('copy_if', inverse, zero, cx.fields[side + '_fixed'])
    cx.release(zero)
    point, rate = cx.temp(1, len(links)), cx.temp(1, len(links))
    work = cx.temp(1, 1)
    for index, link in enumerate(links):
        for local, (node, weight) in enumerate(link):
            for target, source, scale in ((point, temperature, weight), (rate, inverse, weight * weight)):
                dest = target.cols(index)
                cx.issue('scale', work if local else dest, source.cols(node), scale)
                if local:
                    cx.issue('add', dest, dest, work)
    cx.release(work)
    cx.fields[side + '_point_temperature'] = point
    return inverse, rate


def _absorbed(cx, argument):
    """Compute 1-exp(-x) without cancellation: series on [0, 18/32], then five doublings."""
    small = cx.binary('lt', argument, 18.)
    reduced = cx.select(small, argument, 0.)
    cx.issue('scale', reduced, reduced, -1 / 32)
    value = cx.binary('fill', reduced, 1 / 362880)
    for coefficient in (1 / 40320, 1 / 5040, 1 / 720, 1 / 120, 1 / 24, 1 / 6, .5, 1.):
        cx.issue('mul', value, value, reduced)
        cx.issue('offset', value, value, coefficient)
    cx.issue('mul', value, value, reduced)
    cx.issue('neg', value, value)
    for _ in range(5):
        cx.issue('scale', reduced, value, -1.)
        cx.issue('offset', reduced, reduced, 2.)
        cx.issue('mul', value, value, reduced)
    cx.release(reduced)
    result = cx.select(small, value, 1.)
    cx.release(value)
    cx.release(small)
    return result


def _exchange(cx, rate):
    conductance = emit_recip(cx, cx.fields['resistance'])
    exposure = cx.binary('mul', conductance, cx.fields['dt'])
    cx.release(conductance)
    active = cx.select(cx.fields['connected'], exposure, 0.)
    cx.release(exposure)
    argument = cx.binary('mul', rate, active)
    absorbed = _absorbed(cx, argument)
    cx.release(argument)
    inverse = emit_recip_or(cx, rate, rate, 0.)
    cx.issue('mul', absorbed, absorbed, inverse)
    cx.release(inverse)
    cx.issue('copy_if', active, absorbed, rate)
    cx.release(absorbed)
    gap = cx.binary('sub', cx.fields['fem_point_temperature'], cx.fields['cable_point_temperature'])
    cx.issue('mul', gap, gap, active)
    cx.release(active)
    cx.fields['exchange_heat'] = gap


def _advance(cx, side, links, inverse, sign):
    temperature = cx.fields[side + '_temperature']
    heat = cx.binary('fill', temperature, 0.)
    work = cx.temp(1, 1)
    for index, link in enumerate(links):
        for node, weight in link:
            cx.issue('scale', work, cx.fields['exchange_heat'].cols(index), sign * weight)
            cx.issue('add', heat.cols(node), heat.cols(node), work)
    cx.release(work)
    return _commit(cx, side, heat, inverse)


def _commit(cx, side, heat, inverse):
    temperature = cx.fields[side + '_temperature']
    negative = cx.binary('neg', heat)
    reaction = cx.select(cx.fields[side + '_fixed'], negative, 0.)
    cx.release(negative)
    delta = cx.binary('mul', heat, inverse)
    cx.release(inverse)
    updated = cx.binary('copy', temperature)
    candidate = cx.binary('add', temperature, delta)
    magnitude = cx.binary('mask_bits', delta, 0x7fffffff)
    cx.issue('copy_if', updated, candidate, magnitude)
    for tile in (delta, candidate, magnitude):
        cx.release(tile)
    cx.fields[side + '_temperature'] = updated
    cx.fields[side + '_heat'] = heat
    cx.fields[side + '_fixed_heat'] = reaction
    total = cx.temp(1, 1)
    if reaction.shape[0] == 1:
        cx.issue('sum_cols', total, reaction)
    else:
        cx.issue('fill', total, total, 0.)
        for node in range(reaction.shape[0]):
            cx.issue('add', total, total, reaction.rows(node, 1))
    return total


def emit(cx, corners, ends):
    fem_inv, rate = _sample(cx, 'fem', corners)
    cable_inv, cable_rate = _sample(cx, 'cable', ends)
    cx.issue('add', rate, rate, cable_rate)
    cx.release(cable_rate)
    _exchange(cx, rate)
    cx.release(rate)
    boundary = _advance(cx, 'fem', corners, fem_inv, -1.)
    other = _advance(cx, 'cable', ends, cable_inv, 1.)
    cx.issue('add', boundary, boundary, other)
    cx.release(other)
    magnitude = cx.binary('mask_bits', boundary, 0x7fffffff)
    cx.fields['boundary_heat'] = cx.select(magnitude, boundary, 0.)
    cx.release(magnitude)
    cx.release(boundary)


def _links(elements, indices, weights, size, width):
    elements, indices = np.asarray(elements), np.asarray(indices)
    if elements.ndim != 2 or elements.shape[1] != width or indices.ndim != 1:
        raise ValueError('invalid topology shape')
    for values, limit in ((elements, size), (indices, len(elements))):
        if values.dtype.kind not in 'iu' or not all(0 <= int(value) < limit for value in values.flat):
            raise ValueError('invalid thermal link indices')
    if any(len(set(row)) != width for row in elements):
        raise ValueError('repeated element node')
    if weights.shape != (len(indices), width) or any(
        not all(value >= 0 for value in row) or not abs(sum(row) - 1) <= 8 * np.finfo(np.float32).eps
        for row in weights
    ):
        raise ValueError('invalid material weights')
    return tuple(tuple(zip(map(int, elements[index]), map(float, row), strict=True))
                 for index, row in zip(indices, weights, strict=True))


def build(tets, owner, weights, edges, segment, fraction, nfem, ncable, G=1):
    """Specialize static element indices and material coordinates only."""
    fraction = np.asarray(fraction, np.float32)
    if fraction.ndim != 1 or len(owner) != len(segment) or not len(owner):
        raise ValueError('expected matching nonempty link arrays')
    linear = np.asarray([(1 - value, value) for value in fraction], np.float32)
    corners = _links(tets, owner, np.asarray(weights, np.float32), nfem, 4)
    ends = _links(edges, segment, linear, ncable, 2)
    cx = _conv.Context(G)
    count = len(owner)
    widths = (nfem, nfem, ncable, ncable, count, count, count, nfem, ncable)
    types = (np.float32,) * 6 + (np.int32,) * 3
    for name, width, dtype in zip(BINDING.reads, widths, types, strict=True):
        cx.fields[name] = cx.temp(1, width, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, corners, ends)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(types) + len(outputs)

    @nki.jit
    def kernel(fem_temperature, fem_capacity, cable_temperature, cable_capacity, resistance, dt,
               connected, fem_fixed, cable_fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (fem_temperature, fem_capacity, cable_temperature, cable_capacity, resistance, dt,
                  connected, fem_fixed, cable_fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(types)], types)


def prepare(tets, owner, weights, edges, segment, fraction, resistance,
            fem_temperature, fem_capacity, cable_temperature, cable_capacity, dt, *,
            connected=True, fem_fixed=False, cable_fixed=False):
    """Pack broadcast inputs and allocate output descriptors for Kernel.batches."""
    for temperature in (fem_temperature, cable_temperature):
        if temperature.dtype != np.float32 or temperature.ndim != 2:
            raise TypeError('expected float32 (env, node) temperatures')
        if len(temperature) != len(fem_temperature) or not np.isfinite(temperature).all():
            raise ValueError('expected matching environments and finite temperatures')
    nenv = len(fem_temperature)
    fem, cable, links = fem_temperature.shape, cable_temperature.shape, (nenv, len(owner))
    step = np.asarray(dt, np.float32)
    if step.ndim == 1:
        step = step[:, None]
    step = np.broadcast_to(step, (nenv, 1))
    fem_capacity = np.broadcast_to(np.asarray(fem_capacity, np.float32), fem)
    cable_capacity = np.broadcast_to(np.asarray(cable_capacity, np.float32), cable)
    resistance = np.broadcast_to(np.asarray(resistance, np.float32), links)
    if not all(np.isfinite(cap).all() and (cap > 0).all() for cap in (fem_capacity, cable_capacity)):
        raise ValueError('expected finite positive capacities')
    if not (resistance > 0).all() or not np.isfinite(step).all() or not (step >= 0).all():
        raise ValueError('invalid resistance or time step')
    masks = np.broadcast_to(connected, links), np.broadcast_to(fem_fixed, fem), np.broadcast_to(cable_fixed, cable)
    if any(mask.dtype != np.bool_ for mask in masks):
        raise TypeError('expected boolean masks')
    kernel = build(tets, owner, weights, edges, segment, fraction, fem[1], cable[1])
    outputs = (np.empty(shape, np.float32) for shape in (links, links, links, fem, cable, fem, cable, (nenv,)))
    data = _Data(nenv, np.float32, fem_temperature, fem_capacity, cable_temperature, cable_capacity,
                 resistance, np.broadcast_to(step, links), *masks, *outputs)
    return kernel, data


def run(*args, **kwargs):
    kernel, data = prepare(*args, **kwargs)
    result = kernel.simulate(data)
    return FemCableHeat(*(getattr(result, name) for name in BINDING.writes))


SurfaceHeat = namedtuple('SurfaceHeat', SURFACE_BINDING.writes)
_READS = SURFACE_BINDING.reads + ('material', 'intervals', 'weights')
_WRITES = SURFACE_BINDING.writes + ('occupied',)
_SurfaceData = make_data_class(tuple(dict.fromkeys(_READS + _WRITES)))


def _quadrature(cx, links, edges):
    axis = cx.fields['material']
    first, last = (_conv.gather_static(cx, axis, nodes) for nodes in edges)
    interval = _conv.gather_static(cx, cx.fields['intervals'], links)
    descending = cx.binary('greater', first, last)
    negative = cx.binary('neg', interval)
    for index in range(2):
        cx.issue('copy_if', interval.cols(index), negative.cols(index), descending)
    cx.release(negative)
    for endpoint in (first, last):
        negative = cx.binary('neg', endpoint)
        cx.issue('copy_if', endpoint, negative, descending)
        cx.release(negative)
    cx.release(descending)
    reverse = cx.binary('greater', interval.cols(0), interval.cols(1))
    start = cx.select(reverse, interval.cols(1), interval.cols(0))
    end = cx.select(reverse, interval.cols(0), interval.cols(1))
    cx.release(interval)
    clip = cx.binary('greater', start, first)
    left = cx.select(clip, start, first)
    cx.issue('greater', clip, end, last)
    right = cx.select(clip, last, end)
    cx.release(clip)
    occupied = cx.binary('greater', right, left)
    cx.fields['occupied'] = occupied
    half = cx.binary('sub', right, left)
    cx.issue('scale', half, half, .5)
    offset = cx.temp(len(links), 1)
    for index in range(len(links)):
        factor = 1 + (2 * (index % 2) - 1) / 3**.5
        cx.issue('scale', offset.rows(index, 1), half.rows(index, 1), factor)
    span = cx.binary('sub', last, first)
    inverse = emit_recip(cx, span)
    fraction = cx.binary('mul', half, inverse)
    local = cx.binary('sub', left, first)
    cx.issue('add', local, local, offset)
    cx.issue('mul', local, local, inverse)
    trace = cx.binary('sub', left, start)
    cx.issue('add', trace, trace, offset)
    cx.issue('sub', span, end, start)
    trace_inverse = emit_recip_or(cx, span, occupied, 0.)
    cx.issue('mul', trace, trace, trace_inverse)
    for tile in (first, last, start, end, left, right, half, offset, span, inverse, trace_inverse):
        cx.release(tile)
    remaining = cx.binary('neg', local)
    cx.issue('offset', remaining, remaining, 1.)
    linear = (remaining, local)
    weights = _conv.gather_static(cx, cx.fields['weights'], links)
    complement = cx.binary('neg', trace)
    cx.issue('offset', complement, complement, 1.)
    bary = []
    for corner in range(3):
        begin, finish = weights.cols(corner), weights.cols(corner + 3)
        low = cx.select(reverse, finish, begin)
        high = cx.select(reverse, begin, finish)
        cx.issue('mul', low, low, complement)
        cx.issue('mul', high, high, trace)
        cx.issue('add', low, low, high)
        cx.release(high)
        bary.append(low)
    for tile in (reverse, weights, trace, complement):
        cx.release(tile)
    return fraction, bary, linear


def _geometry(cx, faces, edges, links, fraction):
    origin, tangent, other = (_conv.gather_static(cx, cx.fields['fem_position'], nodes) for nodes in faces)
    cx.issue('sub', tangent, tangent, origin)
    cx.issue('sub', other, other, origin)
    cx.release(origin)
    area = cx.temp(len(links), 1)
    cx.issue('fill', area, area, 0.)
    for left, right in ((1, 2), (2, 0), (0, 1)):
        normal = cx.binary('mul', tangent.cols(left), other.cols(right))
        product = cx.binary('mul', tangent.cols(right), other.cols(left))
        cx.issue('sub', normal, normal, product)
        cx.issue('abs', product, normal)
        cx.issue('add', area, area, product)
        cx.release(normal)
        cx.release(product)
    cx.release(tangent)
    cx.release(other)
    start, delta = (_conv.gather_static(cx, cx.fields['cable_position'], nodes) for nodes in edges)
    cx.issue('sub', delta, delta, start)
    cx.issue('mul', delta, delta, delta)
    squared = cx.temp(len(links), 1)
    cx.issue('sum_cols', squared, delta)
    cx.release(start)
    cx.release(delta)
    zero = cx.binary('fill', squared, 0.)
    nonzero = cx.binary('greater', squared, zero)
    safe = cx.select(nonzero, squared, 1.)
    length = emit_rsqrt(cx, safe)
    cx.issue('mul', length, length, squared)
    cx.issue('mul', length, length, fraction)
    active = _conv.gather_static(cx, cx.fields['active'], links)
    valid = cx.binary('greater', area, zero)
    for mask in (active, nonzero, cx.fields['occupied']):
        cx.issue('mul', valid, valid, mask)
    cx.fields['valid'] = valid
    cx.fields['length'] = cx.select(valid, length, 0.)
    for tile in (area, active, length, zero, nonzero, safe, squared, fraction):
        cx.release(tile)


def _point(cx, side, nodes, basis):
    temperature = cx.fields[side + '_temperature']
    base = _conv.gather_static(cx, temperature, nodes[0])
    total = cx.binary('fill', base, 0.)
    for indices, weight in zip(nodes[1:], basis[1:], strict=True):
        delta = _conv.gather_static(cx, temperature, indices)
        cx.issue('sub', delta, delta, base)
        cx.issue('mul', delta, delta, weight)
        cx.issue('add', total, total, delta)
        cx.release(delta)
    cx.issue('add', total, base, total)
    point = cx.select(cx.fields['valid'], total, 0.)
    cx.fields[side + '_point_temperature'] = point
    cx.release(base)
    cx.release(total)
    return point


def _deposit(cx, side, nodes, basis, exchange):
    heat = cx.binary('fill', cx.fields[side + '_temperature'], 0.)
    parts = [cx.binary('mul', exchange, weight) for weight in basis]
    for index, targets in enumerate(zip(*nodes, strict=True)):
        for node, part in zip(targets, parts, strict=True):
            dest = heat.rows(node, 1)
            cx.issue('add', dest, dest, part.rows(index, 1))
    for tile in (*parts, *basis):
        cx.release(tile)
    inverse = emit_recip(cx, cx.fields[side + '_capacity'])
    zero = cx.binary('fill', inverse, 0.)
    cx.issue('copy_if', inverse, zero, cx.fields[side + '_fixed'])
    cx.release(zero)
    return _commit(cx, side, heat, inverse)


def emit_surface(cx, faces, ncable):
    """Reserve two lanes per (link, edge); occupancy differs from physical validity."""
    links = tuple(link for link in range(len(faces)) for _ in range(2 * (ncable - 1)))
    edges = tuple(tuple(index // 2 % (ncable - 1) + end for index in range(len(links))) for end in range(2))
    corners = tuple(zip(*(faces[link] for link in links), strict=True))
    fraction, bary, linear = _quadrature(cx, links, edges)
    _geometry(cx, corners, edges, links, fraction)
    fem = _point(cx, 'fem', corners, bary)
    cable = _point(cx, 'cable', edges, linear)
    coefficient = _conv.gather_static(cx, cx.fields['conductivity'], links)
    rate = cx.select(cx.fields['valid'], coefficient, 0.)
    gap = cx.binary('sub', fem, cable)
    cx.issue('mul', rate, rate, cx.fields['length'])
    cx.issue('mul', rate, rate, gap)
    cx.release(gap)
    cx.release(coefficient)
    cx.fields['heat_rate'] = rate
    exchange = cx.binary('mul_rows', rate, cx.fields['dt'])
    cx.fields['exchange_heat'] = exchange
    negative = cx.binary('neg', exchange)
    boundary = _deposit(cx, 'fem', corners, bary, negative)
    cx.release(negative)
    other = _deposit(cx, 'cable', edges, linear, exchange)
    cx.issue('add', boundary, boundary, other)
    cx.release(other)
    cx.fields['boundary_heat'] = boundary


def build_surface(faces, nfem, ncable, G=1):
    """Specialize only face indices and sizes. Material coordinates are runtime ports."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or ncable < 2:
        raise ValueError('expected nonempty triangles and at least two cable nodes')
    if faces.dtype.kind not in 'iu' or not all(0 <= int(node) < nfem for node in faces.flat):
        raise ValueError('face outside FEM state')
    count = len(faces)
    sizes = ((nfem, 3), (ncable, 3), (nfem, 1), (nfem, 1), (ncable, 1), (ncable, 1), (count, 1), (1, 1),
             (count, 1), (nfem, 1), (ncable, 1), (ncable, 1), (count, 2), (count, 6))
    types = (np.float32,) * 8 + (np.int32,) * 3 + (np.float32,) * 3
    cx = _conv.Context(G)
    for name, size, dtype in zip(_READS, sizes, types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    emit_surface(cx, faces.tolist(), ncable)
    for name in ('valid', 'occupied'):
        mask = cx.fields[name]
        cx.fields[name] = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', cx.fields[name], mask)
        cx.release(mask)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in _WRITES)
    cx.instructions['DMA'] += len(types) + len(outputs)

    @nki.jit
    def kernel(fem_position, cable_position, fem_temperature, fem_capacity, cable_temperature, cable_capacity,
               conductivity, dt, active, fem_fixed, cable_fixed, material, intervals, weights):
        inputs = (fem_position, cable_position, fem_temperature, fem_capacity, cable_temperature, cable_capacity,
                  conductivity, dt, active, fem_fixed, cable_fixed, material, intervals, weights)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(SURFACE_BINDING.segment, _READS, _WRITES, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def prepare_surface(kernel, material, intervals, weights, fem_position, cable_position, fem_temperature,
                    fem_capacity, cable_temperature, cable_capacity, conductivity, dt, *, active=True,
                    fem_fixed=False, cable_fixed=False):
    """Pack a batch without locating intersections or evaluating quadrature on the host."""
    nenv = len(fem_temperature)
    nfem, ncable = (shape[2] for shape in kernel.shapes[:2])
    count = kernel.shapes[6][2]
    fem, cable, links = (nenv, nfem), (nenv, ncable), (nenv, count)
    for value, shape in ((fem_position, (*fem, 3)), (cable_position, (*cable, 3)),
                         (fem_temperature, fem), (cable_temperature, cable)):
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError('expected finite float32 positions and temperatures matching the topology')

    def pack(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    masks = np.broadcast_to(active, links), np.broadcast_to(fem_fixed, fem), np.broadcast_to(cable_fixed, cable)
    if any(mask.dtype != np.bool_ for mask in masks):
        raise TypeError('expected boolean masks')
    material = pack(material, cable)
    intervals = pack(intervals, (*links, 2))
    weights = pack(weights, (*links, 2, 3))
    increasing = (material[:, 1:] > material[:, :-1]).all(1)
    decreasing = (material[:, 1:] < material[:, :-1]).all(1)
    if not np.isfinite(material).all() or not (increasing | decreasing).all():
        raise ValueError('expected strictly monotone material coordinates')
    lower, upper = material.min(1)[:, None, None], material.max(1)[:, None, None]
    if not (intervals >= lower).all() or not (intervals <= upper).all():
        raise ValueError('interval outside cable material domain')
    error = abs(weights.sum(-1, dtype=np.float64) - 1)
    if not (weights >= 0).all() or not (error <= 3 * np.finfo(np.float32).eps).all():
        raise ValueError('invalid barycentric endpoints')
    fem_capacity, cable_capacity = pack(fem_capacity, fem), pack(cable_capacity, cable)
    for capacity in (fem_capacity, cable_capacity):
        if not np.isfinite(capacity).all() or not (capacity > 0).all():
            raise ValueError('expected positive finite capacities')
    step = np.asarray(dt, np.float32)
    step = pack(step[:, None] if step.ndim == 1 else step, (nenv, 1))
    conductivity = pack(conductivity, links)
    for value in (step, conductivity[masks[0]]):
        if not np.isfinite(value).all() or not (value >= 0).all():
            raise ValueError('expected nonnegative finite dt and enabled conductivity')
    points = (nenv, 2 * count * (ncable - 1))
    outputs = (np.empty(shape, np.float32) for shape in (points,) * 5 + (fem, cable, fem, cable, (nenv,)))
    return _SurfaceData(nenv, np.float32, fem_position, cable_position, fem_temperature, fem_capacity,
                        cable_temperature, cable_capacity, conductivity, step, *masks, material, intervals, weights,
                        np.empty(points, bool), *outputs, np.empty(points, bool))


def surface_heat(kernel, *args, **kwargs):
    """Return the reference point order for shared material layouts; use simulate for ragged batches."""
    return unpack_surface(kernel.simulate(prepare_surface(kernel, *args, **kwargs)))


def unpack_surface(result):
    occupied = result.occupied
    if len(occupied) and not (occupied.sum(1) == occupied[0].sum()).all():
        raise ValueError('ragged points: use kernel.simulate with the occupied mask')
    width = int(occupied[0].sum()) if len(occupied) else 0
    return SurfaceHeat(*(getattr(result, name)[occupied].reshape(len(occupied), width) if index < 6
                         else getattr(result, name) for index, name in enumerate(SURFACE_BINDING.writes)))
