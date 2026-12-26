"""Batched float32 control transitions with device-resident history selection."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class InterpolationHistory(NamedTuple):
    origin: np.ndarray
    target: np.ndarray
    start: np.ndarray
    end: np.ndarray
    time: np.ndarray


class InterpolationResult(NamedTuple):
    ctrl: np.ndarray
    phase: np.ndarray
    history: InterpolationHistory


BINDING = Binding('action_interpolation',
                  ('current', 'target', 'time', 'start', 'end', 'old_origin', 'old_target',
                   'old_start', 'old_end', 'old_time', 'reset'),
                  ('ctrl', 'phase', 'origin', 'next_target', 'next_start', 'next_end', 'next_time', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_CONTROLS = {'current', 'target', 'old_origin', 'old_target', 'origin', 'ctrl', 'next_target'}
_INTS = {'reset', 'phase', 'valid'}


def _same(cx, left, right):
    delta = cx.binary('sub', left, right)
    cx.issue('abs', delta, delta)
    cx.issue('le', delta, delta, 0.)
    return delta


def emit(cx, mode):
    fields = cx.fields
    current, target, time, start, end = (fields[name] for name in BINDING.reads[:5])
    keep = cx.binary('lt', fields['reset'], 1)
    rewind = cx.binary('greater', fields['old_time'], time)
    cx.issue('mul', rewind, rewind, keep)
    cx.issue('lt', fields['valid'], rewind, 1.)
    cx.release(rewind)
    for name in ('start', 'end', 'target'):
        same = _same(cx, fields[name], fields['old_' + name])
        if same.shape[1] > 1:
            row = cx.temp(1, 1)
            cx.issue('min_cols', row, same)
            cx.release(same)
            same = row
        cx.issue('mul', keep, keep, same)
        cx.release(same)
    origin = fields['origin']
    cx.issue('copy', origin, current)
    for col in range(current.shape[1]):
        cx.issue('copy_if', origin.cols(col), fields['old_origin'].cols(col), keep)
    cx.release(keep)

    before = cx.binary('greater', start, time)
    pending = cx.binary('greater', end, time)
    done = cx.binary('lt', pending, 1.)
    cx.issue('lt', before, before, 1.)
    cx.issue('add', fields['phase'], before, done)
    cx.release(before)
    inside = cx.binary('greater', time, start)
    cx.issue('mul', inside, inside, pending)
    cx.release(pending)
    duration = cx.binary('sub', end, start)
    safe = cx.select(inside, duration, 1.)
    cx.release(duration)
    elapsed = cx.binary('sub', time, start)
    numerator = cx.select(inside, elapsed, 0.)
    cx.release(elapsed)
    weight = emit_div(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    if mode == 'smooth':
        factor = cx.binary('scale', weight, -2.)
        cx.issue('offset', factor, factor, 3.)
        cx.issue('mul', weight, weight, weight)
        cx.issue('mul', weight, weight, factor)
        cx.release(factor)
    ctrl = fields['ctrl']
    cx.issue('copy', ctrl, origin)
    blend = cx.binary('sub', target, origin)
    for col in range(current.shape[1]):
        cx.issue('mul', blend.cols(col), blend.cols(col), weight)
    cx.issue('add', blend, blend, origin)
    for col in range(current.shape[1]):
        cx.issue('copy_if', ctrl.cols(col), blend.cols(col), inside)
        cx.issue('copy_if', ctrl.cols(col), target.cols(col), done)
    for tile in (blend, weight, inside, done):
        cx.release(tile)
    for name in ('target', 'start', 'end', 'time'):
        cx.issue('copy', fields['next_' + name], fields[name])


def build(m, G=1, *, mode='linear'):
    """Specialize by model control width (or integer width) and transition mode."""
    if mode not in ('linear', 'smooth'):
        raise ValueError('mode must be linear or smooth')
    if hasattr(m, 'cache'):
        return m.cache((__name__, G, mode), lambda: build(m.nu, G, mode=mode))
    width = max(1, getattr(m, 'nu', m))
    cx = _conv.Context(G)
    names = BINDING.reads + BINDING.writes
    for name in names:
        cx.fields[name] = cx.temp(1, width if name in _CONTROLS else 1, nl.int32 if name in _INTS else nl.float32)
    emit(cx, mode)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = len(names)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(current, target, time, start, end, old_origin, old_target, old_start, old_end, old_time, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (current, target, time, start, end, old_origin, old_target, old_start, old_end, old_time, reset)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in range(count, len(names)):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    types = tuple(np.int32 if name in _INTS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:count], types)


def bind(current, target, time, start, end, *, history=None, reset_ids=()):
    if current.ndim != 2:
        raise ValueError('expected a control matrix')
    nenv, width = current.shape
    command = InterpolationHistory(current, target, start, end, time)
    for state in (command,) if history is None else (command, history):
        for index, value in enumerate(state):
            shape = current.shape if index < 2 else (nenv,)
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError('expected matching finite float32 frames')
        if (state.end < state.start).any():
            raise ValueError('end precedes start')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset IDs')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset_ids outside batch')
    reset = np.full(nenv, history is None, np.int32)
    if ids.size:
        reset[ids] = 1
    old = command if history is None else history
    if not width:
        current = target = np.zeros((nenv, 1), np.float32)
        old = InterpolationHistory(current, target, old.start, old.end, old.time)
    return _Data(nenv, np.float32, current, target, time, start, end, *old, reset,
                 np.empty_like(current), np.empty(nenv, np.int32), np.empty_like(current), np.empty_like(target),
                 np.empty_like(start), np.empty_like(end), np.empty_like(time), np.empty(nenv, np.int32))


def result(data, width):
    if not data.valid.all():
        raise ValueError('time rewind requires reset')
    history = InterpolationHistory(data.origin[:, :width], data.next_target[:, :width],
                                   data.next_start, data.next_end, data.next_time)
    return InterpolationResult(data.ctrl[:, :width], data.phase, history)


def interpolate(current, target, time, start, end, *, mode='linear', history=None, reset_ids=()):
    data = bind(current, target, time, start, end, history=history, reset_ids=reset_ids)
    width = current.shape[1]
    return result(build(width, mode=mode).simulate(data), width)
