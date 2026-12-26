"""One sample-and-hold tick, with private array ports matching the reference control_clock."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('control_clock',
                  ('action', 'period', 'phase', 'last', 'valid', 'frozen',
                   'requested', 'active', 'terminated', 'reset'),
                  ('ctrl', 'accepted', 'period', 'phase', 'last', 'valid', 'frozen'))
_BASE = 1 << 21
_SHIFTS = np.arange(3) * 21


class ClockState(NamedTuple):
    period: np.ndarray
    phase: np.ndarray
    last: np.ndarray
    valid: np.ndarray
    frozen: np.ndarray


class ClockResult(NamedTuple):
    ctrl: np.ndarray
    accepted: np.ndarray
    state: ClockState


def emit(cx, action, period, phase, last, valid, frozen, requested, active, terminated, reset):
    """Consume mutable SBUF state. Ticks are three little-endian base-2**21 limbs."""
    def masked(dst, src, flag):
        cx.ops.append(('masked', dst.ref(), src.ref(), flag.ref()))
        cx.instructions['Vector'] += 1

    def integer(width=1):
        return cx.temp(1, width, nl.int32)

    ctrl = cx.temp(*action.shape)
    accepted, running, flag, zero, diff = integer(), integer(), integer(), integer(3), integer(3)
    cx.issue('fill', zero, zero, 0)
    cx.issue('fill', ctrl, ctrl, 0)
    masked(last, ctrl, reset)
    masked(phase, zero, reset)
    for field in (valid, frozen):
        masked(field, zero.cols(0), reset)
    cx.issue('copy_if', frozen, terminated, terminated)
    cx.issue('greater', running, active, frozen)
    masked(period, requested, running)

    cx.issue('sub', diff, phase, period)
    for index in range(3):
        digit = diff.cols(index)
        if index:
            cx.issue('sub', digit, digit, flag)
        cx.issue('lt' if index < 2 else 'ge', flag, digit, 0)
    masked(phase, zero, flag)
    cx.issue('sum_cols', flag, phase)
    cx.issue('greater', accepted, running, flag)
    masked(last, action, accepted)
    cx.issue('copy_if', valid, accepted, accepted)
    masked(ctrl, last, valid)

    for index in range(3):
        digit = phase.cols(index)
        cx.issue('add', digit, digit, running if not index else flag)
        if index < 2:
            cx.issue('ge', flag, digit, _BASE)
            masked(digit, zero.cols(0), flag)
    cx.issue('sub', diff, phase, period)
    cx.issue('min_cols', flag, diff)
    cx.issue('ge', flag, flag, 0)
    masked(phase, zero, flag)
    for tile in (running, flag, zero, diff):
        cx.release(tile)
    return ctrl, accepted, period, phase, last, valid, frozen


def execute_ops(tiles, ops):
    for op, dest, left, right in ops:
        if op == 'masked':
            dst = _conv._view(tiles, dest)
            mask = _conv._view(tiles, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(tiles, left), predicate=mask)
        else:
            _conv.execute_ops(tiles, ((op, dest, left, right),))


def _build(nu, group):
    cx = _conv.Context(group)
    widths = (max(1, nu), 3, 3, max(1, nu), 1, 1, 3, 1, 1, 1)
    inputs = [cx.temp(1, width, nl.float32 if name in ('action', 'last') else nl.int32)
              for name, width in zip(BINDING.reads, widths, strict=True)]
    targets = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(action, period, phase, last, valid, frozen, requested, active, terminated, reset):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (action, period, phase, last, valid, frozen, requested, active, terminated, reset)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        outputs = []
        for target in targets:
            output = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[target])
            outputs.append(output)
        return tuple(outputs)

    cx.instructions['DMA'] += len(inputs) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.dtype(types[tile.slot]) for tile in inputs))


def build(m, G=1):
    """Build from a Model or the bare control width for standalone array calls."""
    if isinstance(m, int):
        return _build(m, G)
    return m.cache((__name__, G), lambda: _build(m.nu, G))


def _ticks(values, minimum):
    if values.dtype.kind not in 'iu' or (values < minimum).any() or (values > np.iinfo(np.int64).max).any():
        raise ValueError('invalid clock ticks')
    return values.astype(np.int64)


def _pack(values):
    return ((values[..., None] >> _SHIFTS) & (_BASE - 1)).astype(np.int32)


def _unpack(values):
    low, middle, high = values.astype(np.int64).T
    return low | (middle << 21) | (high << 42)


def control_clock(action, state, *, period=None, active=None, terminated=None, reset_ids=(), G=1, launch=None):
    """Dispatch independent physical batches; feed each device state directly to its next tick.

    An optional launch(kernel, *inputs) runs the same physical ports through the trn2 compiler.
    """
    if action.ndim not in (2, 3) or action.dtype != np.float32:
        raise ValueError('expected float32 action frame or sequence')
    frames = action[:, None] if action.ndim == 2 else action
    nenv, steps, nu = frames.shape
    if any(field.shape != (nenv,) for field in (state.period, state.phase, state.valid, state.frozen)):
        raise ValueError('expected one clock per environment')
    if state.last.shape != (nenv, nu) or state.last.dtype != action.dtype:
        raise ValueError('last must match action')
    if state.valid.dtype != np.bool_ or state.frozen.dtype != np.bool_:
        raise ValueError('expected boolean flags')
    cycle, phase = _ticks(state.period, 1), _ticks(state.phase, 0)
    if (phase >= cycle).any():
        raise ValueError('phase outside cycle')

    def schedule(values, default, ticks=False):
        values = np.asarray(default if values is None else values)
        if values.shape == (nenv,):
            values = np.broadcast_to(values[:, None], (nenv, steps))
        if values.shape != (nenv, steps) or (not ticks and values.dtype != np.bool_):
            raise ValueError('invalid clock schedule')
        return _ticks(values, 1) if ticks else values

    requested = schedule(period, cycle, True)
    active = schedule(active, np.ones(nenv, bool))
    terminated = schedule(terminated, np.zeros(nenv, bool))
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset ids')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.int64)] = True
    if not steps:
        frames = np.zeros((nenv, 1, nu), np.float32)
        requested = cycle[:, None]
        active = terminated = np.zeros((nenv, 1), bool)
    kernel = build(nu, G)
    size = 128 * G
    ctrl = np.empty_like(frames)
    accepted = np.empty(frames.shape[:2], bool)
    result = ClockState(cycle.copy(), phase.copy(), np.empty_like(state.last), np.empty_like(state.valid),
                        np.empty_like(state.frozen))
    for start in range(0, nenv, size):
        count = min(size, nenv - start)
        rows = slice(start, start + count)
        lanes = np.zeros(size, np.int64)
        lanes[:count] = np.arange(start, start + count)

        def port(index, values):
            if not values.size:
                return np.zeros(kernel.shapes[index], kernel.dtypes[index])
            return np.ascontiguousarray(values, kernel.dtypes[index]).reshape(kernel.shapes[index])

        history = (port(1, _pack(cycle[lanes])), port(2, _pack(phase[lanes])), port(3, state.last[lanes]),
                   port(4, state.valid[lanes]), port(5, state.frozen[lanes]))
        clear = port(9, reset[lanes])
        for step in range(frames.shape[1]):
            args = (port(0, frames[lanes, step]), *history, port(6, _pack(requested[lanes, step])),
                    port(7, active[lanes, step]), port(8, terminated[lanes, step]), clear)
            outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
            controls, samples, *history = outputs
            ctrl[rows, step] = controls.reshape(size, -1)[:count, :nu]
            accepted[rows, step] = samples.reshape(size)[:count]
            clear = np.zeros_like(clear)
        interval, offset, last, valid, frozen = history
        result.period[rows] = _unpack(interval.reshape(size, 3)[:count])
        result.phase[rows] = _unpack(offset.reshape(size, 3)[:count])
        result.last[rows] = last.reshape(size, -1)[:count, :nu]
        result.valid[rows] = valid.reshape(size)[:count]
        result.frozen[rows] = frozen.reshape(size)[:count]
    return ClockResult(ctrl[:, :steps].reshape(action.shape), accepted[:, :steps].reshape(action.shape[:-1]), result)
