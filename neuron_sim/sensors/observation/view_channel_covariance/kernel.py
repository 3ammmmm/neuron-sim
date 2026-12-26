"""Complete-case covariance on resident group rows, with base-2**21 count digits."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('view_channel_covariance', ('obs', 'mask', 'reset', 'count', 'mean', 'm2'),
                  ('count', 'mean', 'm2'))
_BASE = 1 << 21


class ChannelMoments(NamedTuple):
    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    cx.ops.append(('expand', result.ref(), column.ref(), width))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, width = instruction
        if kind == 'expand':
            value = _conv._view(slots, source)
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=value.broadcast(3, width), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _add_count(cx, digits, increment):
    """Keep the high digit unwrapped so the caller can detect int64 overflow."""
    result = cx.temp(*digits.shape)
    carry = increment
    for index in range(3):
        part = result.cols(index)
        cx.issue('add', part, digits.cols(index), carry)
        if index:
            cx.release(carry)
        if index < 2:
            carry = cx.binary('ge', part, float(_BASE))
            borrowed = cx.binary('scale', carry, float(_BASE))
            cx.issue('sub', part, part, borrowed)
            cx.release(borrowed)
    return result


def _as_float(cx, digits):
    value = cx.binary('scale', digits.cols(2), float(_BASE))
    cx.issue('add', value, value, digits.cols(1))
    cx.issue('scale', value, value, float(_BASE))
    cx.issue('add', value, value, digits.cols(0))
    return value


def emit(cx):
    obs, mask, reset, digits, mean, m2 = (cx.fields[name] for name in BINDING.reads)
    groups, channels = mean.shape
    samples = obs.shape[1] // channels
    valid = cx.temp(groups, samples)
    cx.issue('fill', valid, valid, 1.)
    readings = []
    for index in range(channels):
        start = index * samples
        reading = obs.cols(start, samples)
        readings.append(reading)
        finite = cx.binary('mask_bits', reading, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        cx.issue('mul', valid, valid, finite)
        cx.issue('mul', valid, valid, mask.cols(start, samples))
        cx.release(finite)

    size = cx.temp(groups, 1)
    cx.issue('sum_cols', size, valid)
    active = cx.binary('ge', size, 1.)
    multiple = cx.binary('ge', size, 2.)
    inverse = emit_recip_or(cx, size, multiple, 1.)
    keep = cx.binary('lt', reset, 1.)
    previous = cx.select(_expand(cx, keep, 3), digits, 0.)
    count = _add_count(cx, previous, size)
    old_size = _as_float(cx, previous)
    total = _as_float(cx, count)
    weight = emit_recip_or(cx, total, active, 0.)
    cx.issue('mul', weight, weight, size)
    scale = cx.binary('mul', old_size, weight)
    has_old = cx.binary('ge', old_size, 1.)
    out_mean = cx.select(_expand(cx, keep, channels), mean, 0.)
    out_m2 = cx.select(_expand(cx, keep, channels * channels), m2, 0.)
    centered, deltas = [], []
    for index, reading in enumerate(readings):
        selected = cx.select(valid, reading, 0.)
        average = cx.temp(groups, 1)
        cx.issue('sum_cols', average, selected)
        cx.issue('mul', average, average, inverse)
        expanded = _expand(cx, average, samples)
        cx.issue('sub', selected, selected, expanded)
        cx.release(expanded)
        cx.issue('mul', selected, selected, valid)
        centered.append(selected)
        target = out_mean.cols(index)
        delta = cx.binary('sub', average, target)
        deltas.append(cx.select(has_old, delta, 0.))
        merged = cx.binary('mul', delta, weight)
        cx.release(delta)
        cx.issue('add', merged, target, merged)
        cx.issue('copy_if', average, merged, has_old)
        cx.issue('copy_if', target, average, active)
        cx.release(average)
        cx.release(merged)

    for row in range(channels):
        for col in range(row, channels):
            product = cx.binary('mul', centered[row], centered[col])
            moment = cx.temp(groups, 1)
            cx.issue('sum_cols', moment, product)
            cx.release(product)
            correction = cx.binary('mul', deltas[row], deltas[col])
            cx.issue('mul', correction, correction, scale)
            cx.issue('add', moment, moment, correction)
            cx.release(correction)
            target = out_m2.cols(row * channels + col)
            cx.issue('add', moment, target, moment)
            cx.issue('copy_if', target, moment, active)
            if col != row:
                cx.issue('copy_if', out_m2.cols(col * channels + row), moment, active)
            cx.release(moment)
    return count, out_mean, out_m2


def build(m, G=1):
    """Specialize to (samples, groups, channels); no observation values are captured."""
    samples, groups, channels = m
    if min(m) < 1:
        raise ValueError('positive physical dimensions required')
    cx = _conv.Context(G)
    widths = (samples * channels, samples * channels, 1, 3, channels, channels * channels)
    for name, width in zip(BINDING.reads, widths, strict=True):
        cx.fields[name] = cx.temp(groups, width)
    outputs = tuple(tile.slot for tile in emit(cx))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(widths) + len(outputs)

    @nki.jit
    def covariance(obs, mask, reset, count, mean, m2):
        inputs = obs, mask, reset, count, mean, m2
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        out = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=out[index], src=slots[outputs[index]])
        return out[0], out[1], out[2]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        covariance, shapes[:len(widths)])


def run(obs, state=None, *, mask=None, reset_ids=()):
    """Pack logical axes for NKI simulation and unpack the three committed fields."""
    if obs.ndim != 4 or obs.dtype != np.float32:
        raise ValueError('expected float32 obs (E,B,G,C)')
    nenv, samples, groups, channels = obs.shape
    if mask is None:
        mask = np.ones(obs.shape, bool)
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape not in (obs.shape, obs.shape[:-1]):
        raise ValueError('expected boolean mask (E,B,G,C) or (E,B,G)')
    if mask.ndim == 3:
        mask = np.broadcast_to(mask[..., None], obs.shape)
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= nenv)):
        raise ValueError('invalid reset_ids')
    shapes = ((nenv, groups), (nenv, groups, channels), (nenv, groups, channels, channels))
    types = (np.int64, np.float32, np.float32)
    if state is None:
        state = ChannelMoments(*(np.zeros(shape, dtype) for shape, dtype in zip(shapes, types, strict=True)))
    for field, shape, dtype in zip(state, shapes, types, strict=True):
        if field.shape != shape or field.dtype != dtype:
            raise ValueError('history shapes and dtypes must match')
    if not nenv or not groups:
        return ChannelMoments(*(field.copy() for field in state))
    if not channels or not samples:
        obs = np.zeros((nenv, 1, groups, max(channels, 1)), np.float32)
        mask = np.zeros(obs.shape, bool)
    reset = np.zeros((nenv, groups), np.float32)
    if ids.size:
        reset[ids] = 1
    digits = np.stack([(state.count >> shift) & (_BASE - 1) for shift in (0, 21, 42)], axis=-1)
    data = SimpleNamespace(nenv=nenv, obs=obs.transpose(0, 2, 3, 1), mask=mask.transpose(0, 2, 3, 1),
                           reset=reset, count=digits, mean=state.mean if channels else reset,
                           m2=state.m2 if channels else reset)
    kernel = build(obs.shape[1:])
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    parts, mean, m2 = (np.concatenate(chunk)[:nenv, 0] for chunk in zip(*batches, strict=True))
    if parts[..., 2].max() >= _BASE:
        raise OverflowError('sample count overflow')
    low, middle, high = parts.astype(np.int64).transpose(2, 0, 1)
    count = low | (middle << 21) | (high << 42)
    return ChannelMoments(count, mean[..., :channels], m2[..., :channels * channels].reshape(shapes[2]))
