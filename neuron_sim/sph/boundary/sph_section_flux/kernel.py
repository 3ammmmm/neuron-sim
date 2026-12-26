"""Integrated SPH section flux and directional history for aligned float32 frames."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sph_section_flux', ('start', 'end', 'geometry', 'previous'),
                  ('hits', 'flux', 'history', 'square'))
_SHIFTS = np.arange(0, 64, 16, dtype=np.int64)


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=_exact, steps=0)


def _reduce(cx, target, source):
    cx.ops.append(('sum_particles', target.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1


def _accumulate(cx, previous, flux, history):
    width = flux.shape[1] - 1
    cx.issue('add', history.cols(4, width), previous.cols(4, width), flux.cols(1, width))
    carry = flux.cols(0)
    for digit in range(4):
        total = cx.binary('add', previous.cols(digit), carry)
        if digit:
            cx.release(carry)
        carry = cx.binary('ge', total, 65536.)
        offset = cx.binary('scale', carry, 65536.)
        cx.issue('sub', history.cols(digit), total, offset)
        cx.release(offset)
        cx.release(total)
    cx.release(carry)


def emit(cx, model, constants):
    """Emit on packed resident fields; model is (physical slots, channels)."""
    slots, channels = model
    fields, op = cx.fields, cx.binary
    start, end, geometry, previous = (fields[name] for name in BINDING.reads)
    hits, flux, history, square = (fields[name] for name in BINDING.writes)
    ones = op('fill', start.cols(0), 1.)

    def vector(value):
        result = cx.temp(slots, 3)
        for axis in range(3):
            cx.issue('mul_rows', result.cols(axis), ones, value.cols(axis))
        return result

    tracked = op('mul', start.cols(0), end.cols(0))
    for digit in range(1, 5):
        delta = op('sub', start.cols(digit), end.cols(digit))
        magnitude = op('abs', delta)
        same = op('le', magnitude, 0.)
        cx.issue('mul', tracked, tracked, same)
        for tile in (delta, magnitude, same):
            cx.release(tile)

    first, second = geometry.cols(6, 3), geometry.cols(9, 3)
    normal = emit_cross(cx, first, second)
    norm2 = emit_dot3(cx, normal, normal)
    cx.issue('copy', square, norm2)
    cx.release(norm2)
    axis_normal = vector(normal)
    positions, offsets, distances = [], [], []
    for frame, center in ((start, geometry.cols(0, 3)), (end, geometry.cols(3, 3))):
        position = cx.temp(slots, 3)
        cx.issue('fill', position, position, 0.)
        for axis in range(3):
            cx.issue('copy_if', position.cols(axis), frame.cols(5 + axis), tracked)
        origin = vector(center)
        offset = op('sub', position, origin)
        cx.release(origin)
        positions.append(position)
        offsets.append(offset)
        distances.append(emit_dot3(cx, offset, axis_normal))
    cx.release(axis_normal)
    before, after = distances
    zero = op('fill', before, 0.)
    positive = op('lt', before, 0.)
    negative = op('greater', before, zero)
    nonnegative = op('ge', after, 0.)
    nonpositive = op('le', after, 0.)
    cx.issue('mul', positive, positive, nonnegative)
    cx.issue('mul', negative, negative, nonpositive)
    endpoint = op('mul', nonnegative, nonpositive)
    cx.release(nonnegative)
    cx.release(nonpositive)
    crossing = op('add', positive, negative)
    cx.issue('mul', crossing, crossing, tracked)
    delta = op('sub', before, after)
    denom = cx.select(crossing, delta, 1.)
    cx.issue('mul', before, before, crossing)
    weight = _divide(cx, before, denom)
    cx.issue('copy_if', weight, ones, endpoint)
    final = op('ge', weight, 1.)
    for tile in (tracked, delta, denom, before, after, endpoint):
        cx.release(tile)

    def interpolate(left, right):
        value = op('sub', right, left)
        cx.issue('mul', value, value, weight)
        cx.issue('add', value, left, value)
        cx.issue('copy_if', value, right, final)
        return value

    relative = cx.temp(slots, 3)
    for axis in range(3):
        component = interpolate(offsets[0].cols(axis), offsets[1].cols(axis))
        cx.issue('copy', relative.cols(axis), component)
        cx.release(component)
    for tile in offsets:
        cx.release(tile)
    safe_area = cx.select(square, square, 1.)
    divisor = op('mul_rows', ones, safe_area)
    cx.release(safe_area)
    for axis, dual in enumerate((emit_cross(cx, second, normal), emit_cross(cx, normal, first))):
        basis = vector(dual)
        numerator = emit_dot3(cx, basis, relative)
        coord = _divide(cx, numerator, divisor)
        magnitude = op('abs', numerator)
        outside = op('greater', magnitude, divisor)
        cx.issue('copy_if', crossing, zero, outside)
        cx.issue('copy', hits.cols(5 + axis), coord)
        for tile in (dual, basis, numerator, coord, outside, magnitude):
            cx.release(tile)
    for tile in (ones, normal, divisor, relative):
        cx.release(tile)
    for mask in (positive, negative):
        cx.issue('mul', mask, mask, crossing)
    cx.issue('sub', hits.cols(0), positive, negative)
    cx.issue('fill', hits.cols(1, 4), hits.cols(1, 4), 0.)
    cx.issue('copy_if', hits.cols(1), weight, crossing)
    for axis in range(3):
        world = interpolate(positions[0].cols(axis), positions[1].cols(axis))
        cx.issue('copy_if', hits.cols(2 + axis), world, crossing)
        cx.release(world)
    miss = op('le', crossing, 0.)
    for axis in (5, 6):
        cx.issue('copy_if', hits.cols(axis), zero, miss)
    for tile in (*positions, zero, miss):
        cx.release(tile)

    def amount(frame, mass, index):
        if index == 4:
            temperature = cx.select(crossing, frame.cols(12), 0.)
            capacity = cx.select(crossing, frame.cols(13), 0.)
            cx.issue('mul', temperature, temperature, capacity)
            cx.release(capacity)
            return temperature
        column = 8 + index if index < 4 else 9 + index
        value = cx.select(crossing, frame.cols(column), 0.)
        cx.issue('mul', value, mass, value)
        return value

    for side, mask in enumerate((positive, negative)):
        _reduce(cx, flux.rows(side, 1).cols(0), mask)
    mass0, mass1 = (cx.select(crossing, frame.cols(8), 0.) for frame in (start, end))
    for index in range(5 + channels):
        left, right = (amount(start, mass0, index), amount(end, mass1, index)) if index else (mass0, mass1)
        value = interpolate(left, right)
        for side, mask in enumerate((positive, negative)):
            selected = cx.select(mask, value, 0.)
            _reduce(cx, flux.rows(side, 1).cols(index + 1), selected)
            cx.release(selected)
        cx.release(value)
        if index:
            cx.release(left)
            cx.release(right)
    for tile in (mass0, mass1, crossing, weight, final, positive, negative):
        cx.release(tile)
    _accumulate(cx, previous, flux, history)


def execute_ops(tiles, ops):
    for instruction in ops:
        kind, target, source, _ = instruction
        if kind == 'sum_particles':
            nisa.tensor_reduce(dst=conv._view(tiles, target), data=conv._view(tiles, source),
                               axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            conv.execute_ops(tiles, (instruction,))


def build(count, channels, G=1):
    if type(count) is not int or count < 0 or type(channels) is not int or channels < 1:
        raise ValueError('expected nonnegative slot count and positive channel count')
    slots = max(count, 1)
    cx = conv.Context(G)
    frame = (slots, 14 + channels)
    ledger = (2, 9 + channels)
    sizes = (frame, frame, (1, 12), ledger, (slots, 7), (2, 6 + channels), ledger, (1, 1))
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, (slots, channels), ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def kernel(start, end, geometry, previous):
        tiles = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((start, end, geometry, previous)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=tiles[index])
            results.append(target)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:4])


def _digits(values):
    return ((values[..., None] >> _SHIFTS) & 65535).astype(np.float32)


def _frame(state, shape, channels):
    valid, ids = state['valid'], state['particle_id']
    if valid.shape != shape or valid.dtype != bool or ids.shape != shape or ids.dtype != np.int64:
        raise ValueError('incompatible valid or particle_id')
    parts = [valid[..., None], _digits(ids)]
    for name, width in [('pos', 3), ('mass', 0), ('vel', 3), ('temperature', 0),
                        ('heat_capacity', 0), ('concentration', channels)]:
        value = state[name]
        if value.shape != shape + ((width,) if width else ()) or value.dtype != np.float32:
            raise ValueError(f'incompatible float32 {name}')
        active = value[valid]
        if not np.isfinite(active).all() or (name in ('mass', 'heat_capacity') and np.any(active <= 0)):
            raise ValueError(f'invalid active {name}')
        if name == 'concentration' and np.any((active < 0) | (active > 1)):
            raise ValueError('invalid concentration')
        parts.append(value if width else value[..., None])
    packed = np.concatenate(parts, axis=-1)
    return packed if shape[1] else np.zeros((shape[0], 1, 14 + channels), np.float32)


def _previous(history, envs, channels):
    if history is None:
        return np.zeros((envs, 2, 9 + channels), np.float32)
    parts = []
    for name, width in [('count', 0), ('mass', 0), ('momentum', 3), ('enthalpy', 0), ('species', channels)]:
        value = history[name]
        dtype = np.int64 if name == 'count' else np.float32
        if value.shape != (envs, 2) + ((width,) if width else ()) or value.dtype != dtype:
            raise ValueError(f'incompatible history {name}')
        parts.append(_digits(value) if name == 'count' else value if width else value[..., None])
    return np.concatenate(parts, axis=-1)


def _ledger(array, history=False):
    if history:
        count = np.bitwise_or.reduce(array[..., :4].astype(np.int64) << _SHIFTS, axis=-1)
        array = array[..., 3:]
    else:
        count = array[..., 0].astype(np.int64)
    return dict(count=count, mass=array[..., 1], momentum=array[..., 2:5], enthalpy=array[..., 5],
                species=array[..., 6:])


def _run(start, end, center0, center1, half_edges, history, launch):
    envs, count = start['valid'].shape
    channels = start['concentration'].shape[-1]
    leaf = build(count, channels)

    def geometry(value, *tail):
        array = np.broadcast_to(np.asarray(value, np.float32), (envs, *tail))
        if not np.isfinite(array).all():
            raise ValueError('nonfinite geometry')
        return array.reshape(envs, np.prod(tail))

    section = np.concatenate((geometry(center0, 3), geometry(center1, 3), geometry(half_edges, 2, 3)), axis=1)
    data = SimpleNamespace(nenv=envs, start=_frame(start, (envs, count), channels),
                           end=_frame(end, (envs, count), channels), geometry=section,
                           previous=_previous(history, envs, channels))
    chunks = [launch(leaf, args) for args in leaf.batches(data)]
    if not chunks:
        chunks = [(np.empty((0, 1, *shape), np.float32) for shape in
                   ((count, 7), (2, channels + 6), (2, channels + 9), (1, 1)))]
    hits, flux, updated, square = (np.concatenate(parts)[:envs, 0] for parts in zip(*chunks, strict=True))
    if np.any(square == 0):
        raise ValueError('expected independent half edges')
    hits = hits[:, :count]
    return dict(direction=hits[..., 0].astype(np.int8), fraction=hits[..., 1], position=hits[..., 2:5],
                uv=hits[..., 5:7], **_ledger(flux), history=_ledger(updated, True))


def sph_section_flux(start, end, center0, center1, half_edges, history=None):
    """Return the reference fields plus history; feed result['history'] into the next interval."""
    return _run(start, end, center0, center1, half_edges, history, lambda leaf, args: leaf.simulate_batch(*args))
