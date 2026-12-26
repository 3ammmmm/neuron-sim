"""Partition-driven SPH exchange with simultaneous donor and receiver budgets."""

from itertools import combinations
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('sph_phase_transfer',
                  ('pos', 'material', 'mass', 'component_mass', 'saturation', 'partition',
                   'smoothing_length', 'rate', 'dt', 'valid'),
                  ('pair', 'pair_valid', 'pair_exchange', 'exchange', 'component_mass', 'concentration'))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _weights(cx, left, right, table, active):
    forward = cx.binary('greater', right, left)
    reverse = cx.binary('greater', left, right)
    cross = cx.binary('add', forward, reverse)
    cx.issue('mul', active, active, cross)
    low = cx.select(forward, left, right)
    high = cx.select(forward, right, left)
    size = table.shape[0]
    cx.issue('scale', low, low, size)
    cx.issue('add', low, low, high)
    ratio = cx.binary('fill', low, 1.)
    ones = cx.binary('fill', low, 1.)
    for first, second in combinations(range(size), 2):
        match = cx.binary('offset', low, -(first * size + second))
        cx.issue('abs', match, match)
        cx.issue('lt', match, match, .5)
        value = cx.binary('mul_rows', ones, table.rows(first, 1).cols(second))
        cx.issue('copy_if', ratio, value, match)
        _release(cx, match, value)
    weights = cx.select(forward, ratio, 1.), cx.select(reverse, ratio, 1.)
    _release(cx, low, high, cross, ratio, ones, forward, reverse)
    return weights


def _requests(cx, ends, pos, material, active, stock, inverse, table, radius, rate, dt):
    first, second = ends
    left, right = (gather_static(cx, pos, ids) for ids in ends)
    cx.issue('sub', left, left, right)
    squared = emit_dot3(cx, left, left)
    _release(cx, left, right)
    radius2 = cx.binary('mul', radius)
    ones = cx.binary('fill', squared, 1.)
    limit = cx.binary('mul_rows', ones, radius2)
    keep = cx.binary('greater', limit, squared)
    for ids in ends:
        mask = gather_static(cx, active, ids)
        cx.issue('mul', keep, keep, mask)
        cx.release(mask)
    phases = [gather_static(cx, material, ids) for ids in ends]
    weights = _weights(cx, *phases, table, keep)
    _release(cx, *phases, limit)
    inv_radius2 = _inverse(cx, radius2)
    cx.issue('mul_rows', squared, squared, inv_radius2)
    radial = cx.binary('sub', ones, squared)
    step = cx.binary('mul', dt, rate)
    fraction = cx.binary('mul_rows', radial, step)
    cx.issue('mul', fraction, fraction, radial)
    cx.issue('mul', fraction, fraction, radial)
    clamp = cx.binary('greater', fraction, ones)
    cx.issue('copy_if', fraction, ones, clamp)
    _release(cx, radius2, inv_radius2, squared, radial, step, ones, clamp)
    concentration = cx.binary('mul', stock, inverse)
    drive = gather_static(cx, concentration, first)
    other = gather_static(cx, concentration, second)
    cx.issue('mul', drive, drive, weights[0])
    cx.issue('mul', other, other, weights[1])
    cx.issue('sub', drive, drive, other)
    cx.issue('mul', drive, drive, fraction)
    _release(cx, other, concentration, fraction)
    for ids, weight in zip(ends, weights, strict=True):
        value = gather_static(cx, inverse, ids)
        cx.issue('mul', weight, weight, value)
        cx.release(value)
    cx.issue('add', weights[0], *weights)
    reciprocal = _inverse(cx, weights[0])
    cx.issue('mul', drive, drive, reciprocal)
    request = cx.select(keep, drive, 0.)
    _release(cx, *weights, reciprocal, drive)
    return keep, request


def _budget(cx, total, available):
    limited = cx.binary('greater', total, available)
    safe = cx.select(limited, total, 1.)
    factor = _inverse(cx, safe)
    cx.issue('mul', factor, factor, available)
    result = cx.select(limited, factor, 1.)
    _release(cx, limited, safe, factor)
    return result


def _limit(cx, edges, request, stock, room):
    negative = cx.binary('lt', request, 0.)
    reverse = cx.binary('neg', request)
    backward = cx.select(negative, reverse, 0.)
    forward = cx.binary('add', request, backward)
    outgoing = cx.binary('fill', stock, 0.)
    incoming = cx.binary('fill', stock, 0.)
    for slot, (first, second) in enumerate(edges):
        for particle, sent, received in ((first, forward, backward), (second, backward, forward)):
            give, take = outgoing.rows(particle, 1), incoming.rows(particle, 1)
            cx.issue('add', give, give, sent.rows(slot, 1))
            cx.issue('add', take, take, received.rows(slot, 1))
    _release(cx, reverse, backward, forward)
    give, take = _budget(cx, outgoing, stock), _budget(cx, incoming, room)
    _release(cx, outgoing, incoming)
    scales = []
    for ids, positive, reversed_flow in (([edge[0] for edge in edges], give, take),
                                         ([edge[1] for edge in edges], take, give)):
        normal = gather_static(cx, positive, ids)
        flipped = gather_static(cx, reversed_flow, ids)
        cx.issue('copy_if', normal, flipped, negative)
        cx.release(flipped)
        scales.append(normal)
    smaller = cx.binary('greater', *scales)
    cx.issue('copy_if', scales[0], scales[1], smaller)
    cx.issue('mul', request, request, scales[0])
    _release(cx, give, take, negative, smaller, *scales)


def _commit(cx, edges, keep, amount, stock):
    slots = len(edges)
    pair = cx.temp(slots, 2, nl.int32)
    flags = cx.temp(slots, 1, nl.int32)
    transfers = cx.temp(slots, 2)
    exchange = cx.binary('fill', stock, 0.)
    for tile, value in ((pair, -1), (flags, 0), (transfers, 0.)):
        cx.issue('fill', tile, tile, value)
    cursor = cx.temp(slots, 1)
    for index in range(slots):
        row = cursor.rows(index, 1)
        cx.issue('fill', row, row, index)
    ones = cx.binary('fill', cursor, 1.)
    index_tile = cx.temp(slots, 1, nl.int32)
    for slot, (first, second) in enumerate(edges):
        value = amount.rows(slot, 1)
        donor, receiver = exchange.rows(first, 1), exchange.rows(second, 1)
        cx.issue('sub', donor, donor, value)
        cx.issue('add', receiver, receiver, value)
        advance = cx.binary('mul_rows', ones, keep.rows(slot, 1))
        mask = cx.binary('abs', cursor)
        cx.issue('lt', mask, mask, .5)
        cx.issue('mul', mask, mask, advance)
        cx.issue('sub', cursor, cursor, advance)
        cx.issue('fill', index_tile, index_tile, 1)
        cx.issue('copy_if', flags, index_tile, mask)
        for end, particle in enumerate((first, second)):
            cx.issue('fill', index_tile, index_tile, particle)
            cx.issue('copy_if', pair.cols(end), index_tile, mask)
        received = cx.binary('mul_rows', ones, value)
        sent = cx.binary('neg', received)
        cx.issue('copy_if', transfers.cols(0), sent, mask)
        cx.issue('copy_if', transfers.cols(1), received, mask)
        _release(cx, advance, mask, received, sent)
    _release(cx, cursor, ones, index_tile)
    return pair, flags, transfers, exchange


def emit(cx, pos, material, mass, component_mass, saturation, partition, smoothing_length, rate, dt, valid,
         *, component):
    """Borrow particle fields, emit a lexicographic prefix and simultaneous updates."""
    count, channels = component_mass.shape
    usable = _finite(cx, mass)
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.issue('mul', usable, usable, positive)
    safe = cx.select(usable, mass, 1.)
    inverse = _inverse(cx, safe)
    _release(cx, safe, positive)
    active = cx.binary('copy', valid)
    cx.issue('mul', active, active, usable)
    clean = cx.binary('fill', pos, 0.)
    for axis in range(3):
        finite = _finite(cx, pos.cols(axis))
        cx.issue('mul', active, active, finite)
        cx.release(finite)
    for axis in range(3):
        cx.issue('copy_if', clean.cols(axis), pos.cols(axis), active)
    stock = cx.select(active, component_mass.cols(component), 0.)
    capacity = cx.select(active, saturation, 0.)
    room = cx.binary('sub', capacity, stock)
    edges = list(combinations(range(count), 2)) or [(0, 0)]
    ends = tuple(zip(*edges, strict=True))
    keep, amount = _requests(cx, ends, clean, material, active, stock, inverse, partition, smoothing_length, rate, dt)
    _release(cx, active, clean)
    _limit(cx, edges, amount, stock, room)
    pair, flags, transfers, exchange = _commit(cx, edges, keep, amount, stock)
    _release(cx, keep, amount, room)
    updated = cx.binary('copy', component_mass)
    total = cx.binary('add', stock, exchange)
    below = cx.binary('lt', total, 0.)
    above = cx.binary('greater', total, capacity)
    cx.issue('copy_if', total, zero, below)
    cx.issue('copy_if', total, capacity, above)
    moving = cx.binary('abs', exchange)
    cx.issue('greater', moving, moving, zero)
    cx.issue('copy_if', updated.cols(component), total, moving)
    _release(cx, stock, capacity, total, below, above, moving, zero)
    concentration = cx.binary('fill', updated, 0.)
    for channel in range(channels):
        ratio = cx.binary('mul', updated.cols(channel), inverse)
        cx.issue('copy_if', concentration.cols(channel), ratio, usable)
        cx.release(ratio)
    _release(cx, usable, inverse)
    return pair, flags, transfers, exchange, updated, concentration


def build(m=None, G=1, *, count=2, channels=1, materials=2, component=0):
    if any(type(size) is not int or size < 1 for size in (count, channels, materials)):
        raise ValueError('expected positive particle, channel and material counts')
    if type(component) is not int or not 0 <= component < channels:
        raise ValueError('invalid component index')
    if m is not None:
        return m.cache((__name__, G, count, channels, materials, component),
                       lambda: build(G=G, count=count, channels=channels, materials=materials, component=component))
    cx = Context(G)
    inputs = (cx.temp(count, 3), cx.temp(count, 1, nl.int32), cx.temp(count, 1), cx.temp(count, channels),
              cx.temp(count, 1), cx.temp(materials, materials), cx.temp(1, 1), cx.temp(1, 1), cx.temp(1, 1),
              cx.temp(count, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, *inputs, component=component))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(pos, material, mass, component_mass, saturation, partition, smoothing_length, rate, dt, valid):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, material, mass, component_mass, saturation, partition, smoothing_length, rate, dt, valid)
        for idx in range(len(sources)):
            nisa.dma_copy(dst=slots[idx], src=sources[idx])
        outputs = []
        execute_ops(slots, ops)
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name in ('valid', 'material') else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], types)


def _prepare(pos, material, mass, component_mass, saturation, component, partition, smoothing_length, rate, dt,
             valid, G):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    material = np.asarray(material)
    mass, field, capacity, table = (np.asarray(value, np.float32)
                                    for value in (mass, component_mass, saturation, partition))
    valid = np.asarray(valid, bool)
    if not material.shape == mass.shape == valid.shape == capacity.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    if field.ndim != 3 or field.shape[:2] != mass.shape:
        raise ValueError('expected component_mass (env, particle, channel)')
    if (not isinstance(component, (int, np.integer)) or isinstance(component, bool)
            or not 0 <= component < field.shape[2]):
        raise ValueError('invalid component index')
    if table.ndim != 2 or table.shape[0] != table.shape[1]:
        raise ValueError('expected square partition matrix')
    for first, second in combinations(range(len(table)), 2):
        if not np.isfinite(table[first, second]) or table[first, second] <= 0:
            raise ValueError('expected positive finite partition ratios')
    active = valid & np.isfinite(pos).all(axis=-1) & np.isfinite(mass) & (mass > 0)
    stock = field[..., component][active]
    if not ((stock >= 0) & (stock <= capacity[active]) & np.isfinite(capacity[active])).all():
        raise ValueError('selected masses must lie within saturation limits')
    if material.dtype.kind not in 'iu' or not ((material[active] >= 0) & (material[active] < len(table))).all():
        raise ValueError('invalid material IDs')
    radius, rate = np.asarray(smoothing_length, np.float32), np.asarray(rate, np.float32)
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing length')
    if rate.ndim or not np.isfinite(rate) or rate < 0 or not (np.isfinite(step) & (step >= 0)).all():
        raise ValueError('expected finite nonnegative rate and dt')
    if not len(table):
        table = np.zeros((1, 1), np.float32)
    leaf = build(G=G, count=max(count, 1), channels=field.shape[2], materials=len(table), component=int(component))
    data = SimpleNamespace(nenv=nenv, pos=pos, material=material, mass=mass, component_mass=field, saturation=capacity,
                           partition=np.broadcast_to(table, (nenv, *table.shape)), dt=step, valid=valid,
                           smoothing_length=np.broadcast_to(radius, (nenv,)), rate=np.broadcast_to(rate, (nenv,)))
    return leaf, data


def _launch(leaf, data, launch):
    nenv, count, channels = data.component_mass.shape
    slots = max(1, count * (count - 1) // 2)
    shapes = ((slots, 2), (slots,), (slots, 2), (count,), (count, channels), (count, channels))
    types = (np.int32, bool, np.float32, np.float32, np.float32, np.float32)
    result = {name: np.zeros((nenv, *shape), dtype)
              for name, shape, dtype in zip(leaf.writes, shapes, types, strict=True)}
    width = 128 * leaf.G
    if count:
        for batch, args in enumerate(leaf.batches(data)):
            for target, tile in zip(result.values(), launch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, *target.shape[1:])[:len(chunk)]
    length = int(result['pair_valid'].sum(axis=1).max(initial=0))
    for name in ('pair', 'pair_valid', 'pair_exchange'):
        result[name] = result[name][:, :length]
    return result


def run(pos, material, mass, component_mass, saturation, component, partition, smoothing_length, rate, dt, valid,
        *, G=1):
    """Simulate one float32 phase-transfer step, trimming the device-produced pair prefix."""
    leaf, data = _prepare(pos, material, mass, component_mass, saturation, component, partition,
                          smoothing_length, rate, dt, valid, G)
    return _launch(leaf, data, leaf.simulate_batch)
