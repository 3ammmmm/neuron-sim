"""One minimum-image slot per unordered pair, with simultaneous SPH fluxes."""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_periodic_transport', (
    'pos', 'mass', 'density', 'temperature', 'conductivity', 'heat_capacity', 'concentration', 'valid',
    'origin', 'box_size', 'periodic', 'smoothing_length', 'diffusivity', 'dt', 'cumulative_exchange'), (
    'wrapped_pos', 'pair', 'pair_valid', 'displacement', 'count', 'pair_heat_rate', 'heat_rate',
    'temperature', 'pair_exchange', 'exchange', 'concentration', 'cumulative_exchange'))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=_exact, steps=0)


def _repeat(cx, value, rows):
    ones = cx.temp(rows, value.shape[1])
    cx.issue('fill', ones, ones, 1.)
    result = cx.binary('mul_rows', ones, value)
    cx.release(ones)
    return result


def _wrap(cx, active):
    fields = cx.fields
    op = cx.binary
    pos = fields['pos']
    size = pos.shape[0]
    low = _repeat(cx, fields['origin'], size)
    width = _repeat(cx, fields['box_size'], size)
    high = op('add', low, width)
    mask = cx.temp(size, 3)
    for axis in range(3):
        cx.issue('copy', mask.cols(axis), active)
    periodic = op('copy', fields['periodic'])
    mask = op('mul_rows', mask, periodic)
    coord = cx.select(mask, pos, low)
    below = op('greater', low, coord)
    inside_high = op('greater', high, coord)
    outside = op('add', below, op('lt', inside_high, 1.))
    distance = op('sub', coord, low)
    quotient = op('mul_rows', distance, _inverse(cx, fields['box_size']))
    turns = cx.temp(size, 3, nl.int32)
    cx.issue('copy', turns, quotient)
    offset = op('sub', distance, op('mul', op('copy', turns), width))
    offset = cx.select(op('lt', offset, 0.), op('add', offset, width), offset)
    offset = cx.select(op('greater', width, offset), offset, op('sub', offset, width))
    value = op('add', low, offset)
    value = cx.select(op('greater', high, value), value, low)
    value = cx.select(op('add', inside_high, op('greater', coord, high)), value, low)
    return cx.select(op('mul', mask, outside), value, pos), periodic


def _geometry(cx, ends, active):
    op = cx.binary
    fields = cx.fields
    slots = len(ends[0])
    wrapped, periodic = _wrap(cx, active)
    fields['wrapped_pos'] = wrapped
    both = op('mul', *(conv.gather_static(cx, active, ids) for ids in ends))
    if active.shape[0] == 1:
        cx.issue('fill', both, both, 0.)
    delta = op('sub', *(conv.gather_static(cx, wrapped, ids) for ids in ends))
    width = _repeat(cx, fields['box_size'], slots)
    shift = op('greater', op('abs', delta), op('scale', width, .5))
    signed = cx.select(op('lt', delta, 0.), op('neg', width), width)
    delta = op('sub', delta, cx.select(op('mul_rows', shift, periodic), signed, 0.))
    for axis in range(3):
        cx.issue('copy', delta.cols(axis), cx.select(both, delta.cols(axis), 0.))
    fields['displacement'] = delta
    squares = op('mul', delta)
    squared = op('add', op('add', squares.cols(0), squares.cols(1)), squares.cols(2))
    radius = fields['smoothing_length']
    square = op('mul', radius)
    enabled = op('mul', both, op('greater', _repeat(cx, square, slots), squared))
    safe = cx.select(op('greater', squared, op('fill', squared, 0.)), squared, 1.)
    distance = op('mul', squared, emit_rsqrt(cx, safe))
    gap = op('sub', _repeat(cx, radius, slots), distance)
    sixth = op('mul', op('mul', square), square)
    factor = op('scale', _inverse(cx, sixth), 45 / pi)
    weight = op('mul_rows', cx.select(op('ge', gap, 0.), gap, 0.), factor)
    return enabled, cx.select(enabled, weight, 0.)


def emit(cx, model, constants):
    ends = constants
    fields = cx.fields
    op = cx.binary
    size, channels = fields['concentration'].shape
    slots = len(ends[0])

    def mul(first, second):
        return op('mul', first, second)

    def gather(value):
        return tuple(conv.gather_static(cx, value, ids) for ids in ends)

    def reduce_pair(first, second):
        result = cx.temp(size, first.shape[1])
        cx.issue('fill', result, result, 0.)
        for slot in range(slots):
            for ids, source in zip(ends, (first, second), strict=True):
                row = result.rows(ids[slot], 1)
                cx.issue('add', row, row, source.rows(slot, 1))
        return result

    def minimum(first, second):
        return cx.select(op('greater', first, second), second, first)

    def budget(capacity, demand):
        limited = op('greater', demand, capacity)
        ratio = mul(capacity, _inverse(cx, cx.select(limited, demand, 1.)))
        return gather(cx.select(limited, ratio, 1.))

    def integer(value):
        result = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', result, value)
        return result

    def nonzero(value):
        return op('greater', op('abs', value), op('fill', value, 0.))

    active = op('copy', fields['valid'])
    zero = op('fill', active, 0.)
    for name in ('pos', 'mass', 'density', 'heat_capacity', 'temperature', 'conductivity'):
        value = fields[name]
        finite = op('lt', op('abs', value), float('inf'))
        for axis in range(value.shape[1]):
            active = mul(active, finite.cols(axis))
        if name in ('mass', 'density', 'heat_capacity'):
            active = mul(active, op('greater', value, zero))
    active = mul(active, op('ge', fields['conductivity'], 0.))
    enabled, kernel = _geometry(cx, ends, active)
    pair = cx.temp(slots, 2, nl.int32)
    for end, ids in enumerate(ends):
        for slot, index in enumerate(ids):
            cell = pair.rows(slot, 1).cols(end)
            cx.issue('fill', cell, cell, index)
    fields['pair'] = pair
    fields['pair_valid'] = integer(enabled)
    fields['count'] = integer(reduce_pair(enabled, enabled))
    mass = cx.select(active, fields['mass'], 1.)
    capacity = cx.select(active, fields['heat_capacity'], 1.)
    inverse_density = _inverse(cx, cx.select(active, fields['density'], 1.))
    first, second = gather(cx.select(active, fields['conductivity'], 0.))
    total = op('add', first, second)
    mean = mul(mul(op('scale', first, 2.), second), _inverse(cx, cx.select(nonzero(total), total, 1.)))
    conductance = mul(mul(mean, mul(*gather(mul(mass, inverse_density)))), kernel)
    request = op('mul_rows', conductance, fields['dt'])
    scale = minimum(*budget(capacity, reduce_pair(request, request)))
    temperature = fields['temperature']
    left, right = gather(cx.select(active, temperature, 0.))
    rate = cx.select(enabled, mul(mul(conductance, scale), op('sub', right, left)), 0.)
    reverse = op('neg', rate)
    heat = cx.temp(slots, 2)
    cx.issue('copy', heat.cols(0), rate)
    cx.issue('copy', heat.cols(1), cx.select(enabled, reverse, 0.))
    fields['pair_heat_rate'] = heat
    fields['heat_rate'] = reduce_pair(rate, reverse)
    energy = op('mul_rows', fields['heat_rate'], fields['dt'])
    updated = op('add', temperature, mul(energy, _inverse(cx, capacity)))
    fields['temperature'] = cx.select(nonzero(energy), updated, temperature)

    weight = mul(mul(*gather(mass)), op('scale', op('add', *gather(inverse_density)), .5))
    base = mul(op('mul_rows', weight, fields['dt']), kernel)
    inverse_mass = _inverse(cx, mass)
    fraction, history = fields['concentration'], fields['cumulative_exchange']
    fields['pair_exchange'] = cx.temp(slots, 2 * channels)
    for name in ('exchange', 'concentration', 'cumulative_exchange'):
        fields[name] = cx.temp(size, channels)
    for channel in range(channels):
        old = fraction.cols(channel)
        content = cx.select(active, old, 0.)
        left, right = gather(content)
        amount = op('mul_rows', base, fields['diffusivity'].cols(channel))
        raw = mul(amount, op('sub', right, left))
        positive = op('ge', raw, 0.)
        incoming = cx.select(positive, raw, 0.)
        outgoing = cx.select(op('lt', raw, 0.), op('neg', raw), 0.)
        give = budget(mul(mass, content), reduce_pair(outgoing, incoming))
        space = mul(mass, op('offset', op('neg', content), 1.))
        take = budget(space, reduce_pair(incoming, outgoing))
        limit = cx.select(positive, minimum(take[0], give[1]), minimum(give[0], take[1]))
        flux = cx.select(enabled, mul(raw, limit), 0.)
        reverse = op('neg', flux)
        cx.issue('copy', fields['pair_exchange'].cols(channel), flux)
        cx.issue('copy', fields['pair_exchange'].cols(channels + channel), cx.select(enabled, reverse, 0.))
        net = reduce_pair(flux, reverse)
        moving = nonzero(net)
        result = op('add', old, mul(net, inverse_mass))
        result = cx.select(op('ge', result, 0.), result, 0.)
        result = cx.select(op('le', result, 1.), result, 1.)
        previous = history.cols(channel)
        cx.issue('copy', fields['exchange'].cols(channel), net)
        cx.issue('copy', fields['concentration'].cols(channel), cx.select(moving, result, old))
        cumulative = cx.select(moving, op('add', previous, net), previous)
        cx.issue('copy', fields['cumulative_exchange'].cols(channel), cumulative)


def build(count, channels, G=1):
    if count < 1 or channels < 1:
        raise ValueError('positive particle and channel counts required')
    cx = conv.Context(G)
    sizes = {'pos': (count, 3), 'concentration': (count, channels), 'cumulative_exchange': (count, channels),
             'diffusivity': (1, channels), 'dt': (1, 1), 'smoothing_length': (1, 1)}
    for name in ('origin', 'box_size', 'periodic'):
        sizes[name] = (1, 3)
    for name in BINDING.reads:
        dtype = nl.int32 if name in ('valid', 'periodic') else nl.float32
        cx.fields[name] = cx.temp(*sizes.get(name, (count, 1)), dtype)
    pairs = [(first, second) for first in range(count) for second in range(first + 1, count)]
    emit(cx, None, tuple(zip(*(pairs or [(0, 0)]), strict=True)))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(pos, mass, density, temperature, conductivity, heat_capacity, concentration, valid, origin,
               box_size, periodic, smoothing_length, diffusivity, dt, cumulative_exchange):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((pos, mass, density, temperature, conductivity, heat_capacity, concentration,
                                        valid, origin, box_size, periodic, smoothing_length, diffusivity, dt,
                                        cumulative_exchange)):
            nisa.dma_copy(dst=slots[index], src=source)
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    types = tuple(np.int32 if name in ('valid', 'periodic') else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:inputs], types)


def pack(pos, mass, density, temperature, conductivity, heat_capacity, concentration, valid, origin,
         box_size, periodic, smoothing_length, diffusivity, dt, cumulative_exchange=None):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, count = pos.shape[:2]
    fraction = np.asarray(concentration, np.float32)
    if fraction.ndim != 3 or fraction.shape[:2] != (nenv, count) or not fraction.shape[-1]:
        raise ValueError('expected concentration (env, particle, channel)')
    history = np.zeros_like(fraction) if cumulative_exchange is None else np.asarray(cumulative_exchange, np.float32)
    if history.shape != fraction.shape:
        raise ValueError('cumulative_exchange must match concentration')
    data = SimpleNamespace(nenv=nenv, pos=pos, concentration=fraction, cumulative_exchange=history)
    for name, value in zip(('mass', 'density', 'temperature', 'conductivity', 'heat_capacity', 'valid'),
                           (mass, density, temperature, conductivity, heat_capacity, valid), strict=True):
        array = np.asarray(value, bool if name == 'valid' else np.float32)
        if array.shape != (nenv, count):
            raise ValueError(f'{name} must match pos')
        setattr(data, name, array)
    for name, value in [('origin', origin), ('box_size', box_size), ('periodic', periodic)]:
        vector = np.asarray(value, bool if name == 'periodic' else np.float32)
        if vector.shape != (3,) or not np.isfinite(vector).all() or (name == 'box_size' and (vector <= 0).any()):
            raise ValueError(f'invalid {name}')
        setattr(data, name, np.broadcast_to(vector, (nenv, 3)))
    radius = np.asarray(smoothing_length, np.float32)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    data.smoothing_length = np.broadcast_to(radius, (nenv,))
    data.dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    diffusion = np.broadcast_to(np.asarray(diffusivity, np.float32), (fraction.shape[-1],))
    if not all(np.isfinite(value).all() and not (value < 0).any() for value in (data.dt, diffusion)):
        raise ValueError('expected nonnegative finite dt and diffusivity')
    data.diffusivity = np.broadcast_to(diffusion, (nenv, len(diffusion)))
    return data


def sph_periodic_transport(pos, mass, density, temperature, conductivity, heat_capacity, concentration, valid,
                           origin, box_size, periodic, smoothing_length, diffusivity, dt, cumulative_exchange=None,
                           *, G=1):
    """Run the float32 physical batches and restore the logical reference shapes."""
    data = pack(pos, mass, density, temperature, conductivity, heat_capacity, concentration, valid, origin,
                box_size, periodic, smoothing_length, diffusivity, dt, cumulative_exchange)
    nenv, count, channels = data.concentration.shape
    pairs = count * (count - 1) // 2
    tails = ((count, 3), (pairs, 2), (pairs,), (pairs, 3), (count,), (pairs, 2), (count,), (count,),
             (pairs, 2, channels), (count, channels), (count, channels), (count, channels))
    result = {}
    for name, tail in zip(BINDING.writes, tails, strict=True):
        dtype = bool if name == 'pair_valid' else np.int32 if name in ('pair', 'count') else np.float32
        result[name] = np.empty((nenv, *tail), dtype)
    if count and nenv:
        leaf = build(count, channels, G)
        batch = 128 * G
        for start, inputs in zip(range(0, nenv, batch), leaf.batches(data), strict=True):
            for target, output in zip(result.values(), leaf.simulate_batch(*inputs), strict=True):
                chunk = target[start:start + batch]
                if chunk.size:
                    chunk[:] = output.reshape(batch, *chunk.shape[1:])[:len(chunk)]
    return result
