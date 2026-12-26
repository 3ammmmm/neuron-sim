"""Pairwise-complete lag curves over a resident, bounded lag grid."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('view_channel_lag', ('first', 'second', 'first_valid', 'second_valid', 'episode', 'limits'),
                  ('overlap', 'correlation', 'valid', 'best_lag', 'best_correlation', 'best_valid'))


class LagResult(NamedTuple):
    lags: np.ndarray
    overlap: np.ndarray
    correlation: np.ndarray
    valid: np.ndarray
    best_lag: np.ndarray
    best_correlation: np.ndarray
    best_valid: np.ndarray


@dataclass
class LagKernel(_conv.Kernel):
    radius: int = 0


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if kind == 'expand':
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'flip_exp':
            nisa.tensor_scalar(dst=dst.view(nl.uint32), data=src.view(nl.uint32), op0=nl.bitwise_xor,
                               operand0=0x7f800000, engine=nisa.vector_engine)
        elif kind == 'max_time':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.maximum, axis=(3,), engine=nisa.vector_engine)
        elif kind in ('min_grid', 'max_grid'):
            nisa.tensor_reduce(dst=dst, data=src, op=nl.minimum if kind == 'min_grid' else nl.maximum,
                               axis=(2, 3), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _op(cx, kind, src, *shape):
    dst = cx.temp(*(shape or src.shape))
    cx.ops.append((kind, dst.ref(), src.ref(), None))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
    return dst


def _sum(cx, tile):
    total = cx.temp(tile.shape[0], 1)
    cx.issue('sum_cols', total, tile)
    return total


def _suffix(cx, episode, time):
    width = time.shape[1]
    labels = cx.binary('copy', episode)
    latest = _op(cx, 'expand', labels.cols(width - 1), 4, width)
    cx.issue('sub', labels, labels, latest)
    cx.release(latest)
    current = cx.binary('fill', time, 1.)
    for limb in range(4):
        diff = labels.rows(limb, 1)
        cx.issue('mul', diff, diff)
        cx.issue('lt', diff, diff, 1.)
        cx.issue('mul', current, current, diff)
    cx.release(labels)
    sentinel = cx.binary('fill', time, -1.)
    mismatch = cx.select(current, sentinel, time)
    cx.release(sentinel)
    boundary = _op(cx, 'max_time', mismatch, 1, 1)
    cutoff = _op(cx, 'expand', boundary, 1, width)
    cx.issue('greater', current, time, cutoff)
    _release(cx, mismatch, boundary, cutoff)
    return current


def _aligned(cx, source, radius):
    width = source.shape[1]
    grid = cx.temp(2 * radius + 1, width)
    cx.issue('fill', grid, grid, 0.)
    for lag in range(-radius, radius + 1):
        length = width - abs(lag)
        if length > 0:
            cx.issue('copy', grid.rows(lag + radius, 1).cols(max(0, -lag), length), source.cols(max(0, lag), length))
    return grid


def _center(cx, values, paired, anchor_mask, inverse):
    """Invert the biased exponent to scale the largest paired magnitude into [2,4)."""
    samples = cx.select(paired, values, 0.)
    cx.release(values)
    magnitude = cx.binary('abs', samples)
    peak = _op(cx, 'max_time', magnitude, samples.shape[0], 1)
    cx.release(magnitude)
    exponent = cx.binary('mask_bits', peak, 0x7f800000)
    small = cx.binary('lt', exponent, 2.**-126)
    cx.issue('fill', peak, peak, 2.**-126)
    cx.issue('copy_if', exponent, peak, small)
    scale = _op(cx, 'flip_exp', exponent)
    _release(cx, peak, small, exponent)
    factors = _op(cx, 'expand', scale, *samples.shape)
    cx.issue('mul', samples, samples, factors)
    _release(cx, scale, factors)
    selected = cx.binary('mul', samples, anchor_mask)
    anchor = _sum(cx, selected)
    cx.release(selected)
    for step in range(2):
        offset = _op(cx, 'expand', anchor, *samples.shape)
        cx.issue('sub', samples, samples, offset)
        cx.issue('mul', samples, samples, paired)
        _release(cx, offset, anchor)
        if step == 0:
            anchor = _sum(cx, samples)
            cx.issue('mul', anchor, anchor, inverse)
    return samples


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    total = _sum(cx, product)
    cx.release(product)
    return total


def _curve(cx, first, second, paired, time, minimum):
    rows, width = paired.shape
    count = _sum(cx, paired)
    indices = _op(cx, 'expand', time, rows, width)
    marked = cx.select(paired, indices, width)
    start = cx.temp(rows, 1)
    cx.issue('min_cols', start, marked)
    cx.release(marked)
    anchor_mask = _op(cx, 'expand', start, rows, width)
    cx.issue('sub', anchor_mask, indices, anchor_mask)
    cx.issue('le', anchor_mask, anchor_mask, 0.)
    cx.issue('mul', anchor_mask, anchor_mask, paired)
    _release(cx, indices, start)
    nonempty = cx.binary('ge', count, 1.)
    divisor = cx.select(nonempty, count, 1.)
    inverse = emit_recip(cx, divisor, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    _release(cx, nonempty, divisor)
    left = _center(cx, _op(cx, 'expand', first, rows, width), paired, anchor_mask, inverse)
    right = _center(cx, second, paired, anchor_mask, inverse)
    _release(cx, inverse, anchor_mask, paired)
    energy = _dot(cx, left, left)
    other = _dot(cx, right, right)
    dot = _dot(cx, left, right)
    _release(cx, left, right)
    cx.issue('mul', energy, energy, other)
    cx.release(other)
    threshold = _op(cx, 'expand', minimum, rows, 1)
    cx.issue('sub', threshold, count, threshold)
    cx.issue('ge', threshold, threshold, 0.)
    positive = cx.binary('ge', energy, 2.**-149)
    valid = cx.binary('mul', threshold, positive)
    safe = cx.select(valid, energy, 1.)
    factor = emit_rsqrt(cx, safe)
    score = cx.binary('mul', dot, factor)
    squared = cx.binary('mul', dot, dot)
    inside = cx.binary('greater', energy, squared)
    clipped = cx.binary('abs', score)
    cx.issue('lt', clipped, clipped, 1.)
    cx.issue('mul', inside, inside, clipped)
    sign = cx.binary('ge', dot, 0.)
    cx.issue('scale', sign, sign, 2.)
    cx.issue('offset', sign, sign, -1.)
    cx.issue('copy_if', sign, score, inside)
    result = cx.select(valid, sign, 0.)
    _release(cx, threshold, positive, safe, factor, score, squared, clipped, inside, sign, dot, energy)
    return count, result, valid


def _peak(cx, lags, score, valid):
    """Reduce in lexicographic order: maximum score, minimum distance, minimum signed lag."""
    candidates = cx.select(valid, score, -2.)
    peak = _op(cx, 'max_grid', candidates, 1, 1)
    maximum = _op(cx, 'expand', peak, *lags.shape)
    winners = cx.binary('sub', candidates, maximum)
    cx.issue('ge', winners, winners, 0.)
    cx.issue('mul', winners, winners, valid)
    distance = cx.binary('abs', lags)
    ranked = cx.select(winners, distance, float('inf'))
    nearest = _op(cx, 'min_grid', ranked, 1, 1)
    limit = _op(cx, 'expand', nearest, *lags.shape)
    cx.issue('greater', limit, distance, limit)
    cx.issue('greater', winners, winners, limit)
    signed = cx.select(winners, lags, float('inf'))
    lag = _op(cx, 'min_grid', signed, 1, 1)
    found = cx.binary('ge', peak, -1.)
    best = cx.select(found, lag, 0.), cx.select(found, peak, 0.), found
    _release(cx, candidates, peak, maximum, winners, distance, ranked, nearest, limit, signed, lag)
    return best


def emit(cx, first, second, first_valid, second_valid, episode, limits, *, radius):
    width = first.shape[1]
    rows = 2 * radius + 1
    time, lags = cx.temp(1, width), cx.temp(rows, 1)
    for index in range(width):
        cx.issue('fill', time.cols(index), time.cols(index), index)
    for index in range(rows):
        cx.issue('fill', lags.rows(index, 1), lags.rows(index, 1), index - radius)
    current = _suffix(cx, episode, time)
    masks = []
    for channel, mask in ((first, first_valid), (second, second_valid)):
        finite = _op(cx, 'finite', channel)
        cx.issue('mul', finite, finite, current)
        cx.issue('mul', finite, finite, mask)
        masks.append(finite)
    paired = _aligned(cx, masks[1], radius)
    cx.issue('mul_rows', paired, paired, masks[0])
    _release(cx, current, *masks)
    bounds = cx.binary('copy', limits)
    low = _op(cx, 'expand', bounds.cols(0), rows, 1)
    high = _op(cx, 'expand', bounds.cols(1), rows, 1)
    cx.issue('sub', low, lags, low)
    cx.issue('sub', high, high, lags)
    for bound in (low, high):
        cx.issue('ge', bound, bound, 0.)
    cx.issue('mul', low, low, high)
    enabled = _op(cx, 'expand', low, rows, width)
    cx.issue('mul', paired, paired, enabled)
    _release(cx, low, high, enabled)
    curve = _curve(cx, first, _aligned(cx, second, radius), paired, time, bounds.cols(2))
    _release(cx, time, bounds)
    outputs = []
    for index, tile in enumerate((*curve, *_peak(cx, lags, curve[1], curve[2]))):
        if index not in (1, 4):
            port = cx.temp(*tile.shape, nl.int32)
            cx.issue('copy', port, tile)
            cx.release(tile)
            tile = port
        outputs.append(tile)
    cx.release(lags)
    return tuple(outputs)


def build(m=None, G=1, *, width=1, radius=0):
    if type(width) is not int or width < 1 or type(radius) is not int or radius < 0:
        raise ValueError('expected positive width and nonnegative lag radius')
    if m is not None:
        return m.cache((__name__, G, width, radius), lambda: build(G=G, width=width, radius=radius))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, width) for _ in range(2)] + [cx.temp(1, width, nl.int32) for _ in range(2)]
    inputs.extend((cx.temp(4, width, nl.int32), cx.temp(1, 3, nl.int32)))
    indices = tuple(tile.slot for tile in emit(cx, *inputs, radius=radius))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(first, second, first_valid, second_valid, episode, limits):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (first, second, first_valid, second_valid, episode, limits)
        for idx in range(len(fields)):
            nisa.dma_copy(dst=slots[idx], src=fields[idx])
        _execute(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return LagKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                     kernel, shapes[:len(inputs)], (np.float32,) * 2 + (np.int32,) * 4, radius=radius)


def bind(first, second, min_lag, max_lag, *, first_valid=None, second_valid=None, episode=None, min_overlap=2):
    """Pack raw histories, four lossless 16-bit label limbs, and runtime limits."""
    if first.ndim != 2 or first.shape != second.shape or first.dtype != np.float32 or second.dtype != np.float32:
        raise ValueError('expected matching float32 histories')
    for value in (min_lag, max_lag, min_overlap):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError('expected integer limits')
    low, high, minimum = int(min_lag), int(max_lag), int(min_overlap)
    if low > high or minimum < 2:
        raise ValueError('expected ordered bounds and min_overlap >= 2')
    nenv, width = first.shape
    masks = []
    for mask in (first_valid, second_valid):
        if mask is None:
            mask = np.ones(first.shape, bool)
        if mask.shape != first.shape or mask.dtype != np.bool_:
            raise ValueError('expected boolean masks matching the histories')
        masks.append(mask)
    if episode is None:
        episode = np.zeros(first.shape, np.int64)
    if episode.shape != first.shape or episode.dtype.kind not in 'iu':
        raise ValueError('expected integer episode labels matching the histories')
    if not width:
        first = second = np.zeros((nenv, 1), np.float32)
        masks = [np.zeros(first.shape, bool)] * 2
        episode = np.zeros(first.shape, np.int64)
    shifts = np.arange(0, 64, 16, dtype=np.uint64)
    limbs = (episode.astype(np.uint64)[:, None, :] >> shifts[None, :, None]) & 65535
    limits = np.broadcast_to([low, high, min(minimum, width + 2)], (nenv, 3))
    return SimpleNamespace(nenv=nenv, first=first, second=second, first_valid=masks[0], second_valid=masks[1],
                           episode=limbs, limits=limits, low=low, high=high)


def evaluate(program, data, launch):
    """Launch all physical batches and unpack the requested columns of the device grid."""
    radius = program.radius
    if program.shapes[0][-1] != data.first.shape[1] or data.low < -radius or data.high > radius:
        raise ValueError('history or requested interval outside program capacity')
    batches = [launch(*args) for args in program.batches(data)]
    fields = []
    for index, dtype in enumerate((np.int64, np.float32, bool, np.int64, np.float32, bool)):
        width = 2 * radius + 1 if index < 3 else 1
        if batches:
            field = np.concatenate([batch[index] for batch in batches]).reshape(-1, width)[:data.nenv]
        else:
            field = np.empty((0, width), dtype)
        field = field[:, data.low + radius:data.high + radius + 1] if index < 3 else field[:, 0]
        fields.append(field.astype(dtype, copy=False))
    return LagResult(np.arange(data.low, data.high + 1, dtype=np.int64), *fields)


def run(first, second, min_lag, max_lag, *, first_valid=None, second_valid=None, episode=None, min_overlap=2,
        G=1, program=None):
    """Simulate the closed lag interval, optionally reusing a fixed-width, fixed-radius program."""
    data = bind(first, second, min_lag, max_lag, first_valid=first_valid, second_valid=second_valid,
                episode=episode, min_overlap=min_overlap)
    if program is None:
        program = build(G=G, width=data.first.shape[1], radius=max(abs(data.low), abs(data.high)))
    return evaluate(program, data, program.simulate_batch)
