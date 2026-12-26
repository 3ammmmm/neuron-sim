"""Frame-wide channel statistics with an explicit, device-resident state merge."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class StatsResult(NamedTuple):
    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray
    variance: np.ndarray
    normalized: np.ndarray
    valid: np.ndarray
    bad: np.ndarray


class Frame(NamedTuple):
    nenv: int
    width: int
    update: bool = True
    clip: float | None = None


BINDING = Binding('observation_stats', ('obs', 'mask', 'count', 'mean', 'm2'), StatsResult._fields)


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'count_add':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.add,
                               engine=nisa.engine.gpsimd)
        elif op in ('center', 'scale_channel'):
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right).broadcast(3, 128),
                               op=nl.subtract if op == 'center' else nl.multiply, engine=nisa.vector_engine)
        elif op == 'indices':
            nisa.iota(dst=dst, pattern=[[0, 1], [0, 1], [1, 128]])
        elif op == 'match':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=_conv._view(slots, right),
                               engine=nisa.vector_engine)
        elif op == 'clip':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.maximum, operand0=-right, op1=nl.minimum, operand1=right,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _channel_op(cx, op, dst, values, channel):
    cx.ops.append((op, dst.ref(), values.ref(), channel.ref()))
    cx.instructions['Vector'] += 1


def _sum(cx, values):
    total = cx.temp(1, 1)
    for index, value in enumerate(values):
        part = cx.temp(1, 1) if index else total
        cx.issue('sum_cols', part, value)
        if index:
            cx.issue('add', total, total, part)
            cx.release(part)
    return total


def _inverse(cx, count):
    live = cx.binary('ge', count, 1.)
    safe = cx.select(live, count, 1.)
    return emit_recip(cx, safe, seed=lambda context, value: context.binary('recip_exact', value), steps=0)


def _first_valid(cx, values, masks):
    indices = cx.temp(1, 128)
    cx.ops.append(('indices', indices.ref(), indices.ref(), None))
    cx.instructions['GpSimd'] += 1
    anchor = cx.temp(1, 1)
    cx.issue('fill', anchor, anchor, 0.)
    for value, valid in reversed(list(zip(values, masks, strict=True))):
        candidate = cx.select(valid, indices, 128.)
        first = cx.temp(1, 1)
        cx.issue('min_cols', first, candidate)
        cx.ops.append(('match', candidate.ref(), indices.ref(), first.ref()))
        cx.instructions['Vector'] += 1
        cx.issue('mul', candidate, candidate, value)
        selected = _sum(cx, [candidate])
        present = cx.binary('lt', first, 128.)
        cx.issue('copy_if', anchor, selected, present)
        for tile in (candidate, selected, first, present):
            cx.release(tile)
    cx.release(indices)
    return anchor


def _residuals(cx, values, masks, center):
    residuals = []
    diff = cx.temp(1, 128)
    for value, valid in zip(values, masks, strict=True):
        _channel_op(cx, 'center', diff, value, center)
        residuals.append(cx.select(valid, diff, 0.))
    cx.release(diff)
    return residuals


def _merge(cx, values, masks, count, mean, m2):
    added = _sum(cx, masks)
    increment = cx.temp(1, 1, nl.int32)
    cx.issue('copy', increment, added)
    total = cx.temp(1, 1, nl.int32)
    cx.ops.append(('count_add', total.ref(), count.ref(), increment.ref()))
    cx.instructions['GpSimd'] += 1
    inverse = _inverse(cx, cx.binary('copy', total))

    anchor = _first_valid(cx, values, masks)
    offsets = _residuals(cx, values, masks, anchor)
    batch_mean = cx.binary('add', anchor, cx.binary('mul', _sum(cx, offsets), _inverse(cx, added)))
    for offset in offsets:
        cx.release(offset)
    residuals = _residuals(cx, values, masks, batch_mean)
    for residual in residuals:
        cx.issue('mul', residual, residual, residual)
    within = _sum(cx, residuals)
    for residual in residuals:
        cx.release(residual)

    old = cx.binary('copy', count)
    weight = cx.select(cx.binary('ge', old, 1.), cx.binary('mul', added, inverse), 1.)
    live = cx.binary('ge', added, 1.)
    delta = cx.select(live, cx.binary('sub', batch_mean, mean), 0.)
    center = cx.binary('add', mean, cx.binary('mul', delta, weight))
    cross = cx.binary('mul', delta, cx.binary('mul', old, weight))
    squares = cx.binary('add', m2, cx.binary('add', within, cx.binary('mul', cross, delta)))
    return total, cx.select(live, center, mean), cx.select(live, squares, m2), inverse


def emit(cx, frame, values, masks, count, mean, m2):
    """Consume sanitized channel-by-environment tiles; return all state and normalized tiles."""
    if frame.update:
        count, mean, m2, inverse = _merge(cx, values, masks, count, mean, m2)
    else:
        inverse = _inverse(cx, cx.binary('copy', count))
    variance = cx.binary('mul', m2, inverse)
    positive = cx.binary('greater', variance, cx.binary('fill', variance, 0.))
    scale = emit_rsqrt(cx, cx.select(positive, variance, 1.))
    outputs = _residuals(cx, values, masks, mean)
    for output in outputs:
        _channel_op(cx, 'scale_channel', output, output, scale)
        if frame.clip is not None:
            cx.ops.append(('clip', output.ref(), output.ref(), float(frame.clip)))
            cx.instructions['Vector'] += 1
    return (count, mean, m2, variance), outputs


def _transpose(dst, src):
    transposed = nl.ndarray((src.shape[1], src.shape[0]), nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=transposed, data=src)
    nisa.tensor_copy(dst=dst, src=transposed, engine=nisa.vector_engine)


def _screen(obs, mask, clean, valid, bad, scratch, good):
    nisa.activation(dst=scratch, data=obs, op=nl.is_finite)
    nisa.tensor_tensor(dst=scratch, data1=mask, data2=scratch, op=nl.greater, engine=nisa.vector_engine)
    nisa.tensor_reduce(dst=bad, data=scratch, op=nl.max, axis=(1,), engine=nisa.vector_engine)
    nisa.tensor_scalar(dst=good, data=bad, op0=nl.less, operand0=1., engine=nisa.vector_engine)
    nisa.tensor_tensor(dst=valid, data1=mask, data2=good.broadcast(1, obs.shape[1]), op=nl.multiply,
                       engine=nisa.vector_engine)
    nisa.memset(dst=clean, value=0., engine=nisa.vector_engine)
    nisa.tensor_copy_predicated(dst=clean, src=obs, predicate=valid.view(nl.uint32))


def build(m: Frame, G=1):
    """Build one static frame, including all of its 128-environment blocks."""
    if G != 1 or m.nenv < 0 or m.width < 1:
        raise ValueError('expected G=1, nonnegative environment count and positive width')
    blocks, width = max(1, (m.nenv + 127) // 128), m.width
    groups = tuple((start, min(start + 128, width)) for start in range(0, width, 128))
    cx = _conv.Context(G)
    state = (cx.temp(1, 1, nl.int32), cx.temp(1, 1), cx.temp(1, 1))
    values = [cx.temp(1, 128) for _ in range(blocks)]
    masks = [cx.temp(1, 128) for _ in range(blocks)]
    results, normalized = emit(cx, m, values, masks, *state)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = tuple(tile.slot for tile in state)
    outputs = tuple(tile.slot for tile in results)
    tiles = tuple((value.slot, mask.slot, norm.slot)
                  for value, mask, norm in zip(values, masks, normalized, strict=True))
    matrix = (128, blocks, width)
    column = (width, 1, 1, 1)
    row_cx = _conv.Context(G)
    for _ in range(6):
        row_cx.temp(blocks, width)
    for _ in range(2):
        row_cx.temp(blocks, 1)
    row_cx.temp(1, 128)
    peak = row_cx.peak + cx.slot_bytes
    if peak > _conv.CAPACITY:
        raise _conv.CapacityError(f'{peak} bytes/partition exceeds {_conv.CAPACITY}')
    counts = {engine: number * len(groups) for engine, number in cx.instructions.items()}
    counts['Tensor'] += 3 * blocks * len(groups)
    counts['Vector'] += 6 * blocks + counts['Tensor']
    counts['Scalar'] += blocks
    counts['DMA'] += 5 + 7 * len(groups)

    @nki.jit
    def kernel(obs, mask, count, mean, m2):
        data = nl.ndarray(matrix, nl.float32, buffer=nl.sbuf)
        selected = nl.ndarray(matrix, nl.int32, buffer=nl.sbuf)
        clean = nl.ndarray(matrix, nl.float32, buffer=nl.sbuf)
        valid = nl.ndarray(matrix, nl.float32, buffer=nl.sbuf)
        scratch = nl.ndarray(matrix, nl.float32, buffer=nl.sbuf)
        norm = nl.ndarray(matrix, nl.float32, buffer=nl.sbuf)
        bad = nl.ndarray((128, blocks, 1), nl.float32, buffer=nl.sbuf)
        good = nl.ndarray((128, blocks, 1), nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=data, src=obs)
        nisa.dma_copy(dst=selected, src=mask)
        for block in range(blocks):
            _screen(data[:, block, :], selected[:, block, :], clean[:, block, :], valid[:, block, :],
                    bad[:, block, :], scratch[:, block, :], good[:, block, :])
        saved = [nl.ndarray(column, dtype=dtype, buffer=nl.shared_hbm)
                 for dtype in (nl.int32, nl.float32, nl.float32, nl.float32)]
        for start, end in groups:
            slots = [nl.ndarray((end - start, *shape[1:]), dtype=dtypes[index], buffer=nl.sbuf)
                     for index, shape in enumerate(shapes)]
            for index, field in enumerate((count, mean, m2)):
                nisa.dma_copy(dst=slots[inputs[index]], src=field[start:end, :, :, :])
            for block, (value, flag, _) in enumerate(tiles):
                _transpose(slots[value][:, 0, 0, :], clean[:, block, start:end])
                _transpose(slots[flag][:, 0, 0, :], valid[:, block, start:end])
            _execute(slots, ops)
            for index, field in enumerate(saved):
                nisa.dma_copy(dst=field[start:end, :, :, :], src=slots[outputs[index]])
            for block, (_, _, out) in enumerate(tiles):
                _transpose(norm[:, block, start:end], slots[out][:, 0, 0, :])
        normalized_out = nl.ndarray(matrix, nl.float32, buffer=nl.shared_hbm)
        valid_out = nl.ndarray(matrix, nl.int32, buffer=nl.shared_hbm)
        bad_out = nl.ndarray((128, blocks, 1), nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=normalized_out, src=norm)
        nisa.dma_copy(dst=valid_out, src=valid)
        nisa.dma_copy(dst=bad_out, src=bad)
        return saved[0], saved[1], saved[2], saved[3], normalized_out, valid_out, bad_out

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, counts, peak, kernel,
                        (matrix, matrix, column, column, column),
                        (np.float32, np.int32, np.int32, np.float32, np.float32))


def observation_stats(obs, count, mean, m2, *, mask=None, update=True, clip=None, launch=None):
    """Pack a frame, launch once, and unpack results. Hardware counters are signed int32."""
    if obs.ndim != 2 or obs.dtype != np.float32:
        raise ValueError('expected a float32 observation frame')
    nenv, width = obs.shape
    if count.shape != (width,) or count.dtype.kind not in 'iu' or (count < 0).any():
        raise ValueError('expected nonnegative channel counts')
    if (count > np.iinfo(np.int32).max).any():
        raise OverflowError('count exceeds int32')
    for field in (mean, m2):
        if field.shape != (width,) or field.dtype != np.float32 or not np.isfinite(field).all():
            raise ValueError('expected finite float32 state vectors')
    if (m2 < 0).any() or ((count == 0) & ((mean != 0) | (m2 != 0))).any():
        raise ValueError('invalid running state')
    if clip is not None:
        clip = np.asarray(clip, np.float32)
        if clip.ndim or not np.isfinite(clip) or clip < 0:
            raise ValueError('expected a finite nonnegative scalar clip')
        clip = float(clip)
    mask = np.ones(nenv, bool) if mask is None else np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape not in ((nenv,), obs.shape):
        raise ValueError('expected a boolean row or reading mask')
    kernel = build(Frame(nenv, width, update, clip))
    blocks = kernel.shapes[0][1]
    padded = np.zeros((128 * blocks, width), np.float32)
    selected = np.zeros(padded.shape, np.int32)
    if nenv:
        padded[:] = obs[0]
        padded[:nenv] = obs
        selected[:nenv] = mask[:, None] if mask.ndim == 1 else mask
    args = tuple(np.ascontiguousarray(field.reshape(blocks, 128, width).swapaxes(0, 1)) for field in (padded, selected))
    args += tuple(np.ascontiguousarray(field, dtype).reshape(width, 1, 1, 1)
                  for field, dtype in zip((count, mean, m2), kernel.dtypes[2:], strict=True))
    raw = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
    total, center, squares, variance = (field.reshape(width) for field in raw[:4])
    if (total < 0).any() or (total > np.iinfo(count.dtype).max).any():
        raise OverflowError('channel count overflow')
    normalized, valid, bad = (field.swapaxes(0, 1).reshape(128 * blocks, -1)[:nenv] for field in raw[4:])
    return StatsResult(total.astype(count.dtype), center, squares, variance, normalized, valid.astype(bool),
                       bad[:, 0].astype(bool))
