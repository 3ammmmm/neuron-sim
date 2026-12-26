"""One asynchronous frame. Clocks use six little-endian radix-2048 limbs."""

from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('observation_schedule',
                  ('obs', 'step', 'period', 'phase', 'delay', 'active', 'reset', 'queue', 'queued_step',
                   'observation', 'source_step'),
                  ('queue', 'queued_step', 'observation', 'source_step', 'valid', 'sample', 'delivery', 'pointer'))
BASE = 2048
LIMBS = 6


class ScheduleResult(NamedTuple):
    queue: np.ndarray
    queued_step: np.ndarray
    observation: np.ndarray
    source_step: np.ndarray
    valid: np.ndarray
    sample: np.ndarray
    delivery: np.ndarray
    pointer: np.ndarray


def _mod(cx, clock, divisor):
    """Horner remainder: each dividend < 2**22, rounded quotient corrected by its residual."""
    inverse = emit_recip(cx, divisor, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    remainder = cx.binary('fill', divisor, 0.)
    rounded = cx.temp(*divisor.shape, nl.int32)
    for index in reversed(range(LIMBS)):
        cx.issue('scale', remainder, remainder, BASE)
        cx.issue('add', remainder, remainder, clock.cols(index))
        quotient = cx.binary('mul', remainder, inverse)
        cx.issue('copy', rounded, quotient)
        cx.issue('copy', quotient, rounded)
        cx.issue('mul', quotient, quotient, divisor)
        cx.issue('sub', remainder, remainder, quotient)
        negative = cx.binary('lt', remainder, 0.)
        cx.issue('mul', negative, negative, divisor)
        cx.issue('add', remainder, remainder, negative)
        _release(cx, negative, quotient)
    _release(cx, inverse, rounded)
    return remainder


def _distance(cx, left, right):
    """Subtract before scaling: exact for nearby stamps, sign preserved for large gaps."""
    gap = cx.binary('sub', left.cols(LIMBS - 1), right.cols(LIMBS - 1))
    for index in reversed(range(LIMBS - 1)):
        delta = cx.binary('sub', left.cols(index), right.cols(index))
        cx.issue('scale', gap, gap, BASE)
        cx.issue('add', gap, gap, delta)
        cx.release(delta)
    return gap


def _overwrite(cx, target, value, mask):
    for column in range(target.shape[1]):
        cx.issue('copy_if', target.cols(column), value.cols(column), mask)


def _matches(cx, left, right):
    diff = cx.binary('sub', left, right)
    cx.issue('mul', diff, diff)
    cx.issue('lt', diff, diff, 1.)
    return diff


def emit(cx, obs, step, period, phase, delay, active, reset, queue, queued_step, observation, source_step):
    """Consume due slots before writing; the four resident history fields are updated in place."""
    groups, width = obs.shape
    capacity = queue.shape[1] // width
    clock, periods, phases, delays, enabled = [cx.binary('copy', tile) for tile in (step, period, phase, delay, active)]
    residue = _mod(cx, clock, periods)
    sample = _matches(cx, residue, phases)
    cx.issue('mul', sample, sample, enabled)
    _release(cx, periods, phases, residue)
    size = cx.binary('fill', delays, capacity)
    pointer = _mod(cx, clock, size)
    cx.release(size)
    immediate = cx.binary('lt', delays, 1.)
    cx.issue('mul', immediate, immediate, sample)
    enqueue = cx.binary('sub', sample, immediate)
    delivery = cx.binary('copy', immediate)
    zero = cx.binary('fill', obs, 0.)
    empty = cx.temp(groups, LIMBS, nl.int32)
    cx.issue('fill', empty, empty, -1)
    _overwrite(cx, observation, zero, reset)
    _overwrite(cx, source_step, empty, reset)
    for slot in range(capacity):
        values = queue.cols(slot * width, width)
        stamp = queued_step.cols(slot * LIMBS, LIMBS)
        old = cx.binary('copy', stamp)
        age = _distance(cx, clock, old)
        due = cx.binary('sub', age, delays)
        cx.issue('ge', due, due, 0.)
        occupied = cx.binary('ge', old.cols(0), 0.)
        cx.issue('mul', due, due, occupied)
        cx.issue('mul', due, due, enabled)
        clear = cx.binary('copy', reset)
        cx.issue('copy_if', clear, due, due)
        _release(cx, age, occupied)
        latest = cx.binary('copy', source_step)
        newer = _distance(cx, old, latest)
        cx.issue('ge', newer, newer, 1.)
        cx.issue('mul', newer, newer, due)
        cx.issue('copy_if', newer, zero.cols(0), reset)
        cx.issue('copy_if', delivery, newer, newer)
        _overwrite(cx, observation, values, newer)
        _overwrite(cx, source_step, stamp, newer)
        _overwrite(cx, values, zero, clear)
        _overwrite(cx, stamp, empty, clear)
        _release(cx, old, latest, newer, due, clear)
        index = cx.binary('fill', pointer, slot)
        write = _matches(cx, pointer, index)
        cx.issue('mul', write, write, enqueue)
        _overwrite(cx, values, obs, write)
        _overwrite(cx, stamp, step, write)
        _release(cx, index, write)
    _overwrite(cx, observation, obs, immediate)
    _overwrite(cx, source_step, step, immediate)
    _release(cx, zero, empty, immediate, enqueue, enabled, delays, clock)
    valid = cx.binary('ge', source_step.cols(0), 0.)
    ports = []
    for tile in (valid, sample, delivery, pointer):
        output = cx.temp(groups, 1, nl.int32)
        cx.issue('copy', output, tile)
        cx.release(tile)
        ports.append(output)
    return queue, queued_step, observation, source_step, *ports


def build(m=None, G=1, *, groups=1, width=1, capacity=1):
    if any(type(size) is not int or size < 1 for size in (groups, width, capacity)) or capacity > BASE:
        raise ValueError('positive dimensions and capacity <= 2048 required')
    if m is not None:
        return m.cache((__name__, G, groups, width, capacity),
                       lambda: build(G=G, groups=groups, width=width, capacity=capacity))
    cx = Context(G)
    widths = (width, LIMBS, 1, 1, 1, 1, 1, capacity * width, capacity * LIMBS, width, LIMBS)
    types = tuple(np.float32 if name in ('obs', 'queue', 'observation') else np.int32 for name in BINDING.reads)
    inputs = [cx.temp(groups, size, nl.float32 if dtype == np.float32 else nl.int32)
              for size, dtype in zip(widths, types, strict=True)]
    indices = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(obs, step, period, phase, delay, active, reset, queue, queued_step, observation, source_step):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (obs, step, period, phase, delay, active, reset, queue, queued_step, observation, source_step)
        for idx in range(len(fields)):
            nisa.dma_copy(dst=slots[idx], src=fields[idx])
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], types)


def _pack(stamps):
    digits = (stamps[..., None] >> (11 * np.arange(LIMBS))) & (BASE - 1)
    digits[stamps == -1] = -1
    return digits.astype(np.int32)


def _unpack(digits):
    stamps = digits[..., -1].astype(np.int64)
    for index in reversed(range(LIMBS - 1)):
        stamps = (stamps << 11) | digits[..., index]
    return stamps


def _integers(values, shape, limit):
    array = np.asarray(values)
    if array.dtype.kind not in 'iu' or array.min(initial=0) < 0 or array.max(initial=0) > limit:
        raise ValueError(f'expected integer clock in [0, {limit}]')
    return np.broadcast_to(array.astype(np.int64, copy=False), shape)


def bind(obs, step, period, phase, delay, state=None, *, active=None, reset_ids=()):
    """Pack only inputs and history; no clock decisions or slot indices on the host."""
    if obs.ndim < 2 or obs.dtype != np.float32:
        raise ValueError('expected float32 observations with environment and group axes')
    shape = obs.shape[:2]
    nenv, groups = shape
    clock = _integers(step, (nenv,), np.iinfo(np.int64).max)
    period = _integers(period, shape, BASE)
    phase = _integers(phase, shape, BASE - 1)
    delay = _integers(delay, shape, BASE - 1)
    if (phase >= period).any():
        raise ValueError('phase must be smaller than period')
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError('expected one boolean active flag per environment')
    reset = np.zeros(nenv, bool)
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected a vector of integer reset IDs')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset outside batch')
    reset[ids.astype(np.int64)] = True
    capacity = int(delay.max(initial=0)) + 1
    slots = (*shape, capacity)
    history = ((*slots, *obs.shape[2:]), slots, obs.shape, shape)
    if state is None:
        queue = np.zeros(history[0], np.float32)
        queued = np.full(slots, -1, np.int64)
        held = np.zeros_like(obs)
        source = np.full(shape, -1, np.int64)
    else:
        queue, queued, held, source = state[:4]
        for field, size, dtype in zip(state[:4], history, (np.float32, np.int64) * 2, strict=True):
            if field.shape != size or field.dtype != dtype:
                raise ValueError('history does not match observation layout')
    return SimpleNamespace(nenv=nenv, obs=obs, step=np.broadcast_to(_pack(clock)[:, None], (*shape, LIMBS)),
                           period=period, phase=phase, delay=delay, active=np.broadcast_to(active[:, None], shape),
                           reset=np.broadcast_to(reset[:, None], shape), queue=queue, queued_step=_pack(queued),
                           observation=held, source_step=_pack(source))


def advance(program, data, launch):
    """Run each physical batch and restore logical shapes and int64 timestamps."""
    batches = [launch(*args) for args in program.batches(data)]
    fields = []
    shape = data.obs.shape[:2]
    targets = (data.queue.shape, data.queued_step.shape, data.obs.shape, data.source_step.shape, *([shape] * 4))
    for index, target in enumerate(targets):
        dtype = np.float32 if index in (0, 2) else np.int32
        if batches:
            field = np.concatenate([batch[index] for batch in batches]).reshape(-1, *target[1:])[:data.nenv]
        else:
            field = np.empty(target, dtype)
        if index in (1, 3):
            field = _unpack(field)
        elif index in (4, 5, 6):
            field = field.astype(bool)
        fields.append(field)
    return ScheduleResult(*fields)


def observation_schedule(obs, step, period, phase, delay, state=None, *, active=None, reset_ids=(), G=1):
    """Simulate one frame. Periods and queue capacity are bounded by 2048."""
    data = bind(obs, step, period, phase, delay, state, active=active, reset_ids=reset_ids)
    program = build(G=G, groups=obs.shape[1], width=prod(obs.shape[2:]), capacity=data.queue.shape[2])
    return advance(program, data, program.simulate_batch)
