"""One frame of independently timestamped float32 observation channels."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.types import Binding

BINDING = Binding('observation_validity',
                  ('sample', 'timestamp', 'valid', 'time', 'max_age', 'default', 'old_sample',
                   'old_timestamp', 'old_valid', 'old_time', 'reset', 'terminated'),
                  ('observation', 'age', 'source', 'usable', 'new_sample', 'new_timestamp', 'seen', 'new_time'))


class SampleHistory(NamedTuple):
    sample: np.ndarray
    timestamp: np.ndarray
    valid: np.ndarray
    time: np.ndarray


class ValidityResult(NamedTuple):
    observation: np.ndarray
    age: np.ndarray
    source: np.ndarray
    valid: np.ndarray
    history: SampleHistory


def _finite(cx, data):
    exponent = cx.binary('mask_bits', data, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _candidate(cx, stamp, values, flag, now):
    good = _finite(cx, stamp)
    components = _finite(cx, values)
    whole = cx.temp(1, 1)
    cx.issue('min_cols', whole, components)
    cx.release(components)
    cx.issue('mul', good, good, whole)
    cx.issue('greater', whole, stamp, now)
    cx.issue('lt', whole, whole, 1.)
    cx.issue('mul', good, good, whole)
    cx.release(whole)
    result = cx.select(flag, good, 0.)
    cx.release(good)
    return result


def emit(cx, model, constants):
    fields = cx.fields
    now = fields['time']
    cx.issue('copy', fields['new_time'], now)
    rollback = cx.binary('greater', fields['old_time'], now)
    keep = cx.binary('lt', rollback, 1.)
    cx.release(rollback)
    zero = cx.binary('fill', now, 0.)
    cx.issue('copy_if', keep, zero, fields['reset'])
    offset = 0
    for channel, (width, mode) in enumerate(model):
        stamp = fields['timestamp'].cols(channel)
        old_stamp = fields['old_timestamp'].cols(channel)
        old = _candidate(cx, old_stamp, fields['old_sample'].cols(offset, width),
                         fields['old_valid'].cols(channel), now)
        cx.issue('mul', old, old, keep)
        accept = _candidate(cx, stamp, fields['sample'].cols(offset, width), fields['valid'].cols(channel), now)
        older = cx.binary('greater', old_stamp, stamp)
        cx.issue('mul', older, older, old)
        cx.issue('copy_if', accept, zero, older)
        cx.release(older)
        seen = old
        cx.issue('copy_if', seen, accept, accept)
        latest = cx.select(accept, stamp, old_stamp)
        elapsed = cx.binary('sub', now, latest)
        age = fields['age'].cols(channel)
        cx.issue('fill', age, age, float('inf'))
        cx.issue('copy_if', age, elapsed, seen)
        cx.release(elapsed)
        expired = cx.binary('greater', age, fields['max_age'].cols(channel))
        cx.issue('mul', expired, expired, seen)
        usable = cx.binary('lt', expired, 1.)
        cx.issue('mul', usable, usable, seen if mode == 'hold' else accept)
        cx.issue('copy', fields['usable'].cols(channel), usable)

        real = cx.binary('sub', zero, accept)
        cx.issue('offset', real, real, 2.)
        source = cx.select(usable, real, 4. if mode == 'default' else 8.)
        cx.release(real)
        never = cx.binary('lt', seen, 1.)
        cx.issue('scale', never, never, 16.)
        cx.issue('scale', expired, expired, 32.)
        cx.issue('add', source, source, never)
        cx.issue('add', source, source, expired)
        cx.issue('copy', fields['source'].cols(channel), source)
        for tile in (source, never, expired):
            cx.release(tile)

        cx.issue('copy_if', seen, zero, fields['terminated'])
        cx.issue('copy', fields['seen'].cols(channel), seen)
        stored = fields['new_timestamp'].cols(channel)
        cx.issue('copy', stored, zero)
        cx.issue('copy_if', stored, latest, seen)
        cx.release(latest)
        for column in range(offset, offset + width):
            value = cx.select(accept, fields['sample'].cols(column), fields['old_sample'].cols(column))
            output = fields['observation'].cols(column)
            cx.issue('copy', output, fields['default'].cols(column) if mode == 'default' else zero)
            cx.issue('copy_if', output, value, usable)
            saved = fields['new_sample'].cols(column)
            cx.issue('copy', saved, zero)
            cx.issue('copy_if', saved, value, seen)
            cx.release(value)
        offset += width
        for tile in (accept, seen, usable):
            cx.release(tile)
    cx.release(keep)
    cx.release(zero)


def build(m, G=1):
    """Specialize only on (widths, mode); all numerical inputs are runtime fields."""
    widths, modes = m
    model = tuple(zip(map(int, widths), modes, strict=True))
    size, channels = sum(map(int, widths)), len(model)
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('time', 'old_time', 'new_time', 'reset', 'terminated'):
            width = 1
        elif name in ('sample', 'default', 'old_sample', 'observation', 'new_sample'):
            width = size
        else:
            width = channels
        integer = name in ('valid', 'old_valid', 'reset', 'terminated', 'source', 'usable', 'seen')
        cx.fields[name] = cx.temp(1, width, nl.int32 if integer else nl.float32)
    emit(cx, model, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def frame(sample, timestamp, valid, time, max_age, default, old_sample, old_timestamp, old_valid,
              old_time, reset, terminated):
        inputs = (sample, timestamp, valid, time, max_age, default, old_sample, old_timestamp, old_valid,
                  old_time, reset, terminated)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            result.append(dest)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame, shapes[:count], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                  for dtype in dtypes[:count]))


def observation_validity(sample, timestamp, valid, time, widths, max_age, mode, default, history=None, *,
                         reset_ids=(), terminated=None):
    """Pack a frame and return the simulator's observation and next history."""
    nenv, size = sample.shape
    widths = np.asarray(widths)
    if widths.ndim != 1 or widths.dtype.kind not in 'iu' or not all(widths > 0) or sum(map(int, widths)) != size:
        raise ValueError('positive channel widths must sum to the sample width')
    channels = len(widths)
    if len(mode) != channels or any(item not in ('hold', 'default', 'invalid') for item in mode):
        raise ValueError('expected one hold/default/invalid mode per channel')
    if history is None:
        history = SampleHistory(np.zeros_like(sample), np.zeros_like(timestamp), np.zeros_like(valid),
                                np.zeros_like(time))
    if terminated is None:
        terminated = np.zeros(nenv, bool)
    grid = (nenv, channels)
    for array, shape, dtype in ((sample, sample.shape, np.float32), (timestamp, grid, np.float32),
                                (time, (nenv,), np.float32), (valid, grid, bool), (default, (size,), np.float32),
                                (max_age, (channels,), np.float32), (terminated, (nenv,), bool),
                                (history.sample, sample.shape, np.float32), (history.timestamp, grid, np.float32),
                                (history.valid, grid, bool), (history.time, (nenv,), np.float32)):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f'expected shape {shape} and dtype {dtype}')
    if not (np.isfinite(time).all() and np.isfinite(default).all() and (max_age >= 0).all()):
        raise ValueError('time and default must be finite and max_age nonnegative')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be an integer sequence')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.int64)] = True
    data = SimpleNamespace(nenv=nenv, sample=sample, timestamp=timestamp, valid=valid, time=time,
                           max_age=np.broadcast_to(max_age, grid), default=np.broadcast_to(default, sample.shape),
                           old_sample=history.sample, old_timestamp=history.timestamp, old_valid=history.valid,
                           old_time=history.time, reset=reset, terminated=terminated)
    kernel = build((widths, mode))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    templates = (sample, timestamp, np.empty(grid, np.uint8), valid, sample, timestamp, valid, time)
    arrays = []
    for index, template in enumerate(templates):
        if batches:
            field = np.concatenate([batch[index] for batch in batches])[:nenv]
            arrays.append(field.reshape(template.shape).astype(template.dtype, copy=False))
        else:
            arrays.append(np.empty_like(template))
    return ValidityResult(*arrays[:4], SampleHistory(*arrays[4:]))
