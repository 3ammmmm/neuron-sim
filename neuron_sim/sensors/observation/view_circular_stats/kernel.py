"""One frame of grouped circular statistics on resident float32 tiles."""

from collections import namedtuple
from math import tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.types import Binding, make_data_class

CircularStats = namedtuple('CircularStats', 'weight_sum sin_sum cos_sum mean concentration valid '
                           'relative relative_valid unwrapped history_valid')
BINDING = Binding('view_circular_stats', ('samples', 'weights', 'mask', 'periods', 'previous', 'known', 'reset'),
                  CircularStats._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_BITS = {'mask', 'known', 'reset', 'valid', 'relative_valid', 'history_valid'}
_CHANNELS = {'samples', 'weights', 'mask', 'relative', 'relative_valid'}
_MAX = float(np.finfo(np.float32).max)


def _center(cx, value, period):
    """Map [-P,P] to (-P/2,P/2], including the positive half-turn tie."""
    op = cx.binary
    half = op('scale', period, .5)
    high = op('greater', value, half)
    low = op('le', op('greater', value, op('neg', half)), 0.)
    return cx.select(low, op('add', value, period), cx.select(high, op('sub', value, period), value))


def _reduce_periods(cx, values, periods):
    """Binary long division: align P by powers of two, then remove one bit per iteration."""
    op = cx.binary
    rest = op('abs', values)
    step = op('copy', periods)
    for shift in (127, 127, 64, 32, 16, 8, 4, 2, 1):
        factor = 2.**shift
        safe = op('le', step, _MAX / factor)
        candidate = cx.select(safe, step, 0.)
        cx.issue('scale', candidate, candidate, factor)
        above = op('greater', candidate, rest)
        cx.issue('le', above, above, 0.)
        cx.issue('mul', safe, above, safe)
        cx.issue('copy_if', step, candidate, safe)
        for tile in (above, candidate, safe):
            cx.release(tile)
    start = len(cx.ops)
    diff = op('sub', rest, step)
    cx.issue('copy_if', rest, diff, op('ge', diff, 0.))
    cx.issue('copy_if', step, op('scale', step, .5), op('greater', step, periods))
    stop = len(cx.ops)
    signed = cx.select(op('signbit', values), op('neg', rest), rest)
    return _center(cx, signed, periods), (start, stop)


def _direction(cx, groups, phase, period, weight, selected, periods):
    op = cx.binary

    def reduce(values):
        result = op('fill', periods, 0.)
        _conv.scatter_add_static(cx, result, groups, values)
        return result

    magnitude = op('abs', phase)
    quarter = op('scale', period, .25)
    outer = op('greater', magnitude, quarter)
    acute = cx.select(outer, op('sub', op('scale', period, .5), magnitude), magnitude)
    radians = op('scale', emit_div(cx, acute, period), tau)
    sine, cosine = emit_sincos(cx, radians)
    sine = cx.select(op('signbit', phase), op('neg', sine), sine)
    cosine = cx.select(op('le', op('abs', op('sub', magnitude, quarter)), 0.), op('fill', cosine, 0.), cosine)
    cosine = cx.select(outer, op('neg', cosine), cosine)
    total = reduce(weight)
    sine, cosine = reduce(op('mul', weight, sine)), reduce(op('mul', weight, cosine))
    vertical, horizontal = op('abs', sine), op('abs', cosine)
    steep = op('greater', vertical, horizontal)
    large = cx.select(steep, vertical, horizontal)
    small = cx.select(steep, horizontal, vertical)
    ratio = emit_div(cx, small, cx.select(op('le', large, 0.), op('fill', large, 1.), large))
    square = op('offset', op('mul', ratio, ratio), 1.)
    length = op('mul', large, op('mul', square, emit_rsqrt(cx, square)))
    valid = op('greater', length, op('scale', total, 2.**-20))
    strength = emit_div(cx, length, cx.select(valid, total, 1.))
    strength = cx.select(valid, cx.select(op('le', strength, 1.), strength, op('fill', total, 1.)), 0.)
    angle = emit_atan2(cx, sine, cosine)
    principal = _center(cx, op('mul', op('scale', angle, 1. / tau), periods), periods)

    anchor = op('neg', periods)
    candidates = cx.select(selected, phase, op('neg', period))
    for channel, group in enumerate(groups):
        row = anchor.rows(group, 1)
        sample = candidates.rows(channel, 1)
        cx.issue('copy_if', row, sample, op('greater', sample, row))
    offset = op('sub', _conv.gather_static(cx, anchor, groups), phase)
    same = op('le', op('abs', offset), 0.)
    opposite = op('le', op('abs', op('sub', offset, op('scale', period, .5))), 0.)
    other = reduce(op('mul', selected, op('le', op('add', same, opposite), 0.)))
    balance = reduce(cx.select(same, weight, op('neg', weight)))
    axis = cx.select(op('le', balance, 0.), op('sub', anchor, op('scale', periods, .5)), anchor)
    mean = cx.select(valid, cx.select(op('le', other, 0.), axis, principal), 0.)
    return total, sine, cosine, mean, strength, valid


def emit(cx, groups):
    """Emit resident operations and return the bounds of the rolled division body."""
    op = cx.binary
    samples, weights, mask, periods, previous, known, reset = (cx.fields[name] for name in BINDING.reads)
    finite = op('mul', op('le', op('abs', samples), _MAX), op('le', op('abs', weights), _MAX))
    selected = op('mul', op('copy', mask), op('mul', finite, op('greater', weights, op('fill', weights, 0.))))
    weight = cx.select(selected, weights, 0.)
    known = op('mul', op('copy', known), op('le', op('copy', reset), 0.))
    previous = cx.select(known, previous, 0.)
    width, count = len(groups), periods.shape[0]
    values = cx.temp(width + count, 1)
    cx.issue('copy', values.rows(0, width), cx.select(selected, samples, 0.))
    cx.issue('copy', values.rows(width, count), previous)
    divisors = _conv.gather_static(cx, periods, (*groups, *range(count)))
    centered, loop = _reduce_periods(cx, values, divisors)
    phase, period = centered.rows(0, width), divisors.rows(0, width)
    stats = _direction(cx, groups, phase, period, weight, selected, periods)
    mean, valid = stats[3], stats[5]
    relative_valid = op('mul', selected, _conv.gather_static(cx, valid, groups))
    relative = _center(cx, op('sub', phase, _conv.gather_static(cx, mean, groups)), period)
    delta = _center(cx, op('sub', mean, centered.rows(width, count)), periods)
    updated = cx.select(valid, op('add', previous, delta), previous)
    outputs = (*stats, cx.select(relative_valid, relative, 0.), relative_valid, updated, cx.select(valid, valid, known))
    for name, tile in zip(BINDING.writes, outputs, strict=True):
        if name in _BITS:
            physical = cx.temp(*tile.shape, nl.int32)
            cx.issue('copy', physical, tile)
            tile = physical
        cx.fields[name] = tile
    return loop


def build(m=None, G=1, *, group_ids=None, ngroup=None):
    """Specialize only the channel layout, never the periods or history."""
    groups = tuple(map(int, m.group_ids if group_ids is None else group_ids)) or (0,)
    count = int(m.ngroup if ngroup is None else ngroup)
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(len(groups) if name in _CHANNELS else count, 1,
                                  nl.int32 if name in _BITS else nl.float32)
    start, stop = emit(cx, groups)
    before, body, after = cx.ops[:start], cx.ops[start:stop], cx.ops[stop:]
    shapes, types = cx.shapes, cx.dtypes
    outputs = [cx.fields[name].slot for name in BINDING.writes]
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(samples, weights, mask, periods, previous, known, reset):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((samples, weights, mask, periods, previous, known, reset)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, before)

        def subtract_bit(index):
            _conv.execute_ops(slots, body)

        nl.fori_loop(0, 277, subtract_bit, unroll=False)
        _conv.execute_ops(slots, after)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _BITS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(samples, group_ids, periods, *, weights=None, mask=None, unwrapped=None, history_valid=None, reset_ids=()):
    """Validate and pack the standalone frame without evaluating any statistics."""
    if samples.ndim != 2 or samples.dtype != np.float32:
        raise ValueError('expected float32 samples (E,C)')
    nenv, width = samples.shape
    periods = np.asarray(periods, np.float32)
    if not periods.ndim:
        periods = periods.reshape(1)
    if periods.ndim != 1 or not periods.size or not (np.isfinite(periods) & (periods > 0)).all():
        raise ValueError('expected finite positive periods')
    groups, ids = np.asarray(group_ids), np.asarray(reset_ids)
    for indices, limit in ((groups, periods.size), (ids, nenv)):
        if indices.ndim != 1 or (indices.size and (indices.dtype.kind not in 'iu' or
                                                  (indices < 0).any() or (indices >= limit).any())):
            raise ValueError('expected integer ids in range')
    if groups.size != width:
        raise ValueError('expected one group per channel')
    shape = (nenv, periods.size)
    reset = np.zeros(shape, bool)
    reset[ids.astype(np.int64)] = True
    if unwrapped is None and history_valid is None:
        unwrapped, history_valid = np.zeros(shape, np.float32), np.zeros(shape, bool)
    if (unwrapped is None or unwrapped.shape != shape or unwrapped.dtype != np.float32 or
            history_valid is None or history_valid.shape != shape or history_valid.dtype != bool or
            not np.isfinite(unwrapped[history_valid & ~reset]).all()):
        raise ValueError('expected paired float32 history and boolean validity, finite where retained')
    weights = np.ones(width, np.float32) if weights is None else np.asarray(weights, np.float32)
    mask = np.ones(width, bool) if mask is None else np.asarray(mask)
    if mask.dtype != bool or any(value.shape not in ((width,), samples.shape) for value in (weights, mask)):
        raise ValueError('expected weights and boolean mask per channel or reading')
    if not width:
        samples = weights = np.zeros((nenv, 1), np.float32)
        mask = np.zeros(samples.shape, bool)
    inputs = (samples, np.broadcast_to(weights, samples.shape), np.broadcast_to(mask, samples.shape),
              np.broadcast_to(periods, shape), unwrapped, history_valid, reset)
    outputs = [np.empty(samples.shape if name in _CHANNELS else shape, bool if name in _BITS else np.float32)
               for name in BINDING.writes]
    return _Data(nenv, np.float32, *inputs, *outputs)


def unpack(data, width):
    return CircularStats(*(getattr(data, name)[:, :width] if name in _CHANNELS else getattr(data, name)
                           for name in BINDING.writes))


def run(samples, group_ids, periods, **kwargs):
    """Simulate a float32 frame, returning history suitable for the next call."""
    data = bind(samples, group_ids, periods, **kwargs)
    kernel = build(group_ids=group_ids, ngroup=data.periods.shape[1])
    return unpack(kernel.simulate(data), samples.shape[1])
