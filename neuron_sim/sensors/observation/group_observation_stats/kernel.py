"""Grouped observation statistics over one padded frame of 128 * G rows."""

import math

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.sensors.observation.observation_stats.kernel import _inverse as _count_inverse
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('group_observation_stats', ('obs', 'group_ids', 'count', 'mean', 'm2', 'mask', 'frozen', 'reset'),
                  ('count', 'mean', 'm2', 'variance', 'normalized', 'valid', 'bad'))


def _expand(cx, source, rows, width):
    if source.shape == (rows, width):
        return source
    result = cx.temp(rows, width)
    cx.ops.append(('expand', result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _reduce(cx, source, ones, maximum=False):
    rows, width = source.shape
    local = source.rows(0, 1)
    for lane in range(1, rows):
        other = source.rows(lane, 1)
        if maximum:
            local = cx.select(cx.binary('greater', local, other), local, other)
        else:
            local = cx.binary('add', local, other)
    result = cx.temp(1, width)
    if maximum:
        peak = cx.temp(1, width)
        cx.ops.append(('peak', peak.ref(), local.ref(), None))
        cx.instructions['GpSimd'] += 1
        local = peak
    cx.ops.append(('replicate' if maximum else 'total', result.ref(), local.ref(), ones.ref()))
    cx.instructions['Tensor'] += 1
    cx.instructions['Vector'] += 1
    return result


def _group(cx, group, inputs, outputs, ones, priority):
    obs, ids, count, mean, squares, _, frozen, reset = inputs
    total, center, merged, variance, normalized, valid, _ = outputs
    rows, width = obs.shape
    op = cx.binary
    keep = _expand(cx, op('lt', reset.rows(group, 1), .5), 1, width)
    old = cx.temp(1, width, nl.int32)
    cx.issue('fill', old, old, 0)
    cx.issue('copy_if', old, count.rows(group, 1), keep)
    old_mean = cx.select(keep, mean.rows(group, 1), 0.)
    old_m2 = cx.select(keep, squares.rows(group, 1), 0.)
    member = op('lt', op('abs', op('offset', ids, -float(group))), .5)
    selected = op('mul', valid, _expand(cx, member, rows, width))
    active = op('lt', frozen.rows(group, 1), .5)
    use = op('mul', selected, _expand(cx, active, rows, width))
    added = _reduce(cx, use, ones)
    increment = cx.temp(1, width, nl.int32)
    cx.issue('copy', increment, added)
    new_count = total.rows(group, 1)
    cx.ops.append(('count_add', new_count.ref(), old.ref(), increment.ref()))
    cx.instructions['GpSimd'] += 1
    inverse = _count_inverse(cx, op('copy', new_count))

    rank = op('mul', use, priority)
    first = _expand(cx, _reduce(cx, rank, ones, maximum=True), rows, width)
    winner = op('greater', rank, op('offset', first, -.5))
    readings = cx.select(use, obs, 0.)
    anchor = _reduce(cx, cx.select(winner, readings, 0.), ones)
    offsets = cx.select(use, op('sub', readings, _expand(cx, anchor, rows, width)), 0.)
    batch = op('add', anchor, op('mul', _reduce(cx, offsets, ones), _count_inverse(cx, added)))
    residual = cx.select(use, op('sub', readings, _expand(cx, batch, rows, width)), 0.)
    within = _reduce(cx, op('mul', residual, residual), ones)
    delta = cx.select(op('ge', added, 1.), op('sub', batch, old_mean), 0.)
    previous = op('copy', old)
    weight = cx.select(op('ge', previous, 1.), op('mul', added, inverse), 1.)
    cross = op('mul', op('mul', delta, op('mul', previous, weight)), delta)
    updated = center.rows(group, 1)
    moment = merged.rows(group, 1)
    var = variance.rows(group, 1)
    cx.issue('add', updated, old_mean, op('mul', delta, weight))
    cx.issue('add', moment, old_m2, op('add', within, cross))
    cx.issue('mul', var, moment, inverse)
    positive = op('greater', var, op('fill', var, 0.))
    scale = emit_rsqrt(cx, cx.select(positive, var, 1.))
    factor = cx.select(positive, scale, 1.)
    diff = op('sub', obs, _expand(cx, updated, rows, width))
    values = op('mul', diff, _expand(cx, factor, rows, width))
    cx.issue('copy_if', normalized, values, selected)


def _release_except(cx, retained):
    for slot in sorted(set(range(len(cx.shapes))) - retained - cx.free):
        _, _, height, columns = cx.shapes[slot]
        cx.release(_conv.Tile(slot, 0, height, 0, columns))


def emit(cx, inputs, clip=None):
    """Resident views use Context(1), with the frame lanes on the rows axis."""
    if cx.G != 1:
        raise ValueError('frame lanes must be on the rows axis')
    caller = set(range(len(cx.shapes))) - cx.free
    inputs = tuple(cx.binary('copy', tile) if index in (1, 5, 6, 7) else tile for index, tile in enumerate(inputs))
    obs, _, count, _, _, mask, _, _ = inputs
    rows, width = obs.shape
    groups = count.shape[0]
    ones = cx.temp(1, 128)
    cx.issue('fill', ones, ones, 1.)
    priority = cx.temp(rows, width)
    cx.ops.append(('priority', priority.ref(), priority.ref(), None))
    cx.instructions['GpSimd'] += 1
    exponent = cx.binary('mask_bits', obs, 0x7f800000)
    finite = cx.binary('lt', exponent, float('inf'))
    rejected = cx.binary('sub', mask, cx.binary('mul', mask, finite))
    invalid = cx.temp(rows, 1)
    cx.issue('sum_cols', invalid, rejected)
    bad = cx.binary('ge', invalid, 1.)
    valid = cx.binary('mul', mask, _expand(cx, cx.binary('lt', bad, .5), rows, width))
    normalized = cx.binary('fill', obs, 0.)
    outputs = (cx.temp(groups, width, nl.int32), *(cx.temp(groups, width) for _ in range(3)), normalized, valid, bad)
    resident = caller | {tile.slot for tile in (*inputs, *outputs, ones, priority)}
    _release_except(cx, resident)
    for group in range(groups):
        _group(cx, group, inputs, outputs, ones, priority)
        _release_except(cx, resident)
    if clip is not None:
        limit = cx.binary('fill', obs, float(clip))
        cx.issue('copy_if', normalized, limit, cx.binary('greater', normalized, limit))
        lower = cx.binary('neg', limit)
        cx.issue('copy_if', normalized, lower, cx.binary('greater', lower, normalized))
    flags = (cx.temp(rows, width, nl.int32), cx.temp(rows, 1, nl.int32))
    for dst, src in zip(flags, (valid, bad), strict=True):
        cx.issue('copy', dst, src)
    result = (*outputs[:5], *flags)
    _release_except(cx, caller | {tile.slot for tile in result})
    return result


def _execute(slots, ops):
    for code, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if code == 'expand':
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        elif code == 'count_add':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.add,
                               engine=nisa.engine.gpsimd)
        elif code == 'priority':
            lanes = dst.shape[2]
            nisa.iota(dst=dst, pattern=[[-1, lanes], [0, dst.shape[3]]], channel_multiplier=-lanes, offset=128 * lanes)
        elif code == 'peak':
            nisa.tensor_partition_reduce(dst=dst[:1, 0, 0, :], data=src[:, 0, 0, :], op=nl.max)
        elif code in ('total', 'replicate'):
            parts = 128 if code == 'total' else 1
            ones = _conv._view(slots, right)
            acc = nl.ndarray((128, dst.shape[3]), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=acc, stationary=ones[:parts, 0, 0, :], moving=src[:parts, 0, 0, :], accumulate=False)
            nisa.tensor_copy(dst=dst[:, 0, 0, :], src=acc, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((code, dest, left, right),))


def build(m=None, G=1, *, groups=1, channels=1, clip=None):
    """Launch once via simulate_batch for the whole frame, with zero-masked padding.

    obs/mask are [128,G,1,channels], group_ids are [128,G,1,1]. Replicate
    count/mean/m2 as [128,1,groups,channels] and frozen/reset as [128,1,groups,1].
    IDs must be in range, flags 0/1, and cumulative counts must fit int32.
    The first three outputs are the next call's state, without repacking.
    """
    if any(type(value) is not int or value < 1 for value in (G, groups, channels)) or channels > 512:
        raise ValueError('expected positive G, groups and 1..512 channels')
    if clip is not None and (not math.isfinite(clip) or clip < 0):
        raise ValueError('expected a finite nonnegative clip')
    if m is not None:
        return m.cache((__name__, G, groups, channels, clip),
                       lambda: build(G=G, groups=groups, channels=channels, clip=clip))
    cx = _conv.Context(1)
    inputs = (cx.temp(G, channels), cx.temp(G, 1, nl.int32), cx.temp(groups, channels, nl.int32),
              cx.temp(groups, channels), cx.temp(groups, channels), cx.temp(G, channels, nl.int32),
              cx.temp(groups, 1, nl.int32), cx.temp(groups, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, inputs, clip))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    frame = (0, 1, 5, *outputs[4:])
    physical = tuple((128, G, 1, shape[-1]) if index in frame else shape for index, shape in enumerate(shapes))
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(obs, group_ids, count, mean, m2, mask, frozen, reset):
        slots = [nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, types, strict=True)]
        for index, data in enumerate((obs, group_ids, count, mean, m2, mask, frozen, reset)):
            nisa.dma_copy(dst=slots[index].reshape(physical[index]), src=data)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(physical[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index].reshape(physical[index]))
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, physical[:len(inputs)], dtypes)
