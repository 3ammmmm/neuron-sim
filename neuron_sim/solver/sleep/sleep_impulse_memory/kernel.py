"""Runtime event and island scans over a read-only sleep snapshot."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_trig
from neuron_sim.types import Binding

BINDING = Binding('sleep_impulse_memory', ('bodies', 'events', 'impulse', 'params', 'control', 'previous', 'memory'),
                  ('identity', 'values', 'masks'))


class History(NamedTuple):
    body_id: np.ndarray
    activity: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


class MemoryResult(NamedTuple):
    history: History
    load: np.ndarray
    single: np.ndarray
    accumulated: np.ndarray
    wake: np.ndarray
    active: np.ndarray


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif op in ('xor', 'min', 'max', 'eq'):
            rhs = _conv._view(slots, right)
            if rhs.shape[3] != src.shape[3]:
                rhs = rhs.broadcast(3, src.shape[3])
            func = nl.bitwise_xor if op == 'xor' else nl.minimum if op == 'min' else (
                nl.maximum if op == 'max' else nl.equal)
            nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=func, engine=nisa.vector_engine)
        elif op == 'zero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, bodies, events, impulse, params, control, previous, memory):
    """One lane per destination body. Stream sources in the accumulation order of the reference."""
    width = bodies.shape[1]
    binary = cx.binary

    def resident():
        return set(range(len(cx.shapes))) - cx.free

    def release_except(keep):
        for slot in resident() - keep:
            rows, cols = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, cols))

    def scan(count):
        accumulators = resident()
        for index in range(count):
            yield index
            release_except(accumulators)

    borrowed = resident()

    def op(kind, left, right=None, dtype=nl.float32, size=None, dst=None):
        if dst is None:
            dst = cx.temp(1, size or left.shape[1], dtype)
        cx.ops.append((kind, dst.ref(), left.ref(), right.ref() if right is not None else None))
        cx.instructions['Vector'] += 1
        return dst

    def same(left, right):
        bits = op('xor', left, right, nl.int32)
        mask = op('zero', bits)
        cx.release(bits)
        return mask

    def match(left, right):
        return binary('mul', same(left.rows(0, 1), right.rows(0, 1)), same(left.rows(1, 1), right.rows(1, 1)))

    def expand(value):
        return op('expand', value, size=width)

    def empty():
        tile = cx.temp(1, width)
        cx.issue('fill', tile, tile, 0.)
        return tile

    def invert(mask):
        return binary('lt', mask, 0.5)

    def row(tile, index):
        return tile.rows(index, 1)

    dt, rate, peak, total, quiet, duration = (row(params, index) for index in range(6))
    reset, selected = (expand(row(control, index)) for index in range(2))
    dynamic = binary('copy', row(bodies, 4))
    keep = binary('mul', dynamic, invert(reset))
    advance = binary('mul', keep, expand(invert(binary('le', dt, 0.))))
    cx.issue('mul', advance, advance, selected)
    old, clock, sleeping = empty(), empty(), empty()
    for index in scan(previous.shape[1]):
        found = binary('mul', keep, match(bodies, previous.cols(index)))
        for dst, src in zip((old, clock, sleeping), (row(memory, 0), row(memory, 1), row(previous, 2)), strict=True):
            value = expand(src.cols(index))
            cx.issue('copy_if', dst, value, found)

    def invalid(value):
        finite = binary('le', value, float(np.finfo(np.float32).max))
        return invert(binary('mul', finite, binary('ge', value, 0.)))

    bad_history = binary('mul', selected, op('max', invalid(old), invalid(clock)))

    load = empty()
    slots = cx.temp(1, width)
    for index in range(width):
        cx.issue('fill', slots.cols(index), slots.cols(index), float(index))
    valid = binary('copy', row(events, 3))
    targets = binary('copy', row(events, 2))
    for index in scan(events.shape[1]):
        target = targets.cols(index)
        if index + 1 < events.shape[1]:
            duplicate = binary('mul', match(events, events.cols(index)), op('eq', targets, target))
            remove = binary('mul', duplicate, op('expand', valid.cols(index), size=events.shape[1]))
            tail = events.shape[1] - index - 1
            later = valid.cols(index + 1, tail)
            cx.issue('mul', later, later, invert(remove).cols(index + 1, tail))
        accept = binary('mul', advance, binary('mul', op('eq', slots, target), expand(valid.cols(index))))
        amount = cx.select(accept, expand(impulse.cols(index)), 0.)
        cx.issue('add', load, load, binary('abs', amount))

    decay = prim_trig.emit_exp(cx, binary('neg', binary('mul', rate, dt)))
    activity = cx.select(advance, binary('add', binary('mul', old, expand(decay)), load), old)
    frame, accumulated, any_sleep, any_awake = empty(), empty(), empty(), empty()
    limit = expand(duration)
    minimum = binary('copy', limit)
    islands = bodies.rows(2, 2)
    isolated = cx.temp(1, width, nl.int32)
    cx.issue('fill', isolated, isolated, -1)
    grouped = invert(binary('mul', same(row(islands, 0), isolated), same(row(islands, 1), isolated)))
    awake = invert(sleeping)
    for index in scan(width):
        member = binary('mul', grouped, match(islands, islands.cols(index)))
        cx.issue('fill', member.cols(index), member.cols(index), 1.)
        cx.issue('mul', member, member, expand(dynamic.cols(index)))
        for dst, src in ((frame, load), (accumulated, activity)):
            cx.issue('add', dst, dst, cx.select(member, expand(src.cols(index)), 0.))
        for dst, src in ((any_sleep, sleeping), (any_awake, awake)):
            value = expand(src.cols(index))
            cx.issue('copy_if', dst, value, binary('mul', member, value))
        op('min', minimum, cx.select(member, expand(clock.cols(index)), limit), dst=minimum)

    single = binary('mul', advance, invert(binary('greater', expand(peak), frame)))
    sustained = binary('mul', advance, invert(binary('greater', expand(total), accumulated)))
    restart = op('max', op('max', single, sustained), binary('mul', any_sleep, any_awake))
    resting = invert(op('max', restart, binary('greater', accumulated, expand(quiet))))
    tick = op('min', binary('add', minimum, expand(dt)), limit)
    elapsed = cx.select(resting, tick, 0.)
    expired = binary('mul', resting, invert(binary('greater', limit, tick)))
    asleep = op('max', invert(op('max', any_awake, restart)), expired)
    next_sleep = cx.select(advance, asleep, sleeping)
    next_clock = cx.select(advance, cx.select(asleep, limit, elapsed), clock)
    active = binary('mul', advance, invert(asleep))
    wake = binary('mul', active, sleeping)

    identity = cx.temp(2, width, nl.int32)
    values = cx.temp(3, width)
    masks = cx.temp(6, width, nl.int32)
    for index in range(2):
        cx.issue('copy', row(identity, index), row(bodies, index))
    if previous.shape[1] == width:
        frozen = invert(selected)
        for index in range(2):
            cx.issue('copy_if', row(identity, index), row(previous, index), frozen)
        for dst, src in ((activity, row(memory, 0)), (next_clock, row(memory, 1)), (next_sleep, row(previous, 2))):
            cx.issue('copy_if', dst, binary('copy', src), frozen)
    for index, field in enumerate((activity, next_clock, load)):
        cx.issue('copy', row(values, index), field)
    for index, field in enumerate((next_sleep, single, sustained, wake, active, bad_history)):
        cx.issue('copy', row(masks, index), field)
    release_except(borrowed | {identity.slot, values.slot, masks.slot})
    return identity, values, masks


def build(m=None, G=1, *, nbody=None, nevent=1, nold=None):
    if m is not None:
        return m.cache((__name__, G, nbody, nevent, nold),
                       lambda: build(G=G, nbody=nbody or m.nbody, nevent=nevent, nold=nold))
    nold = nbody if nold is None else nold
    if not nbody or nbody < 0 or nevent < 0 or nold < 1:
        raise ValueError('invalid body, event or snapshot size')
    cx = _conv.Context(G)
    inputs = (cx.temp(5, nbody, nl.int32), cx.temp(4, max(nevent, 1), nl.int32), cx.temp(1, max(nevent, 1)),
              cx.temp(6, 1), cx.temp(2, 1, nl.int32), cx.temp(3, nold, nl.int32), cx.temp(2, nold))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(bodies, events, impulse, params, control, previous, memory):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((bodies, events, impulse, params, control, previous, memory)):
            nisa.dma_copy(dst=slots[num], src=field)
        _execute(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    types = (np.int32, np.int32, np.float32, np.float32, np.int32, np.int32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def _words(array):
    words = np.ascontiguousarray(array, np.int64).view(np.int32).reshape(*array.shape, 2)
    return words[..., 0], words[..., 1]


def run(body_id, body_island, dynamic, target, source_id, impulse, valid, dt, *, decay_rate,
        single_limit, accumulated_limit, quiet_limit, sleep_duration, history=None, reset=False,
        selected=True, G=1, launch=None):
    """Advance selected rows; unselected rows retain the complete previous snapshot."""
    nenv, nbody = body_id.shape
    if (body_id.dtype.kind not in 'iu' or body_island.shape != body_id.shape or body_island.dtype.kind != 'i'
            or (body_island < -1).any() or dynamic.shape != body_id.shape or dynamic.dtype != bool
            or any(len(np.unique(row)) != nbody for row in body_id)):
        raise ValueError('expected unique body IDs, island labels and dynamic mask')
    if (impulse.ndim != 2 or impulse.shape[0] != nenv or impulse.dtype != np.float32
            or any(field.shape != impulse.shape for field in (target, source_id, valid))
            or target.dtype.kind not in 'iu' or source_id.dtype.kind not in 'iu' or valid.dtype != bool):
        raise ValueError('expected integer targets and sources, float32 impulses and boolean validity')
    params = np.stack([np.broadcast_to(np.asarray(value, np.float32), (nenv,)) for value in
                       (dt, decay_rate, single_limit, accumulated_limit, quiet_limit, sleep_duration)], axis=1)
    if (not np.isfinite(params).all() or (params < 0).any() or (params[:, 2] == 0).any()
            or (params[:, 4] >= params[:, 3]).any()):
        raise ValueError('invalid step, decay, thresholds or duration')
    reset, selected = (np.broadcast_to(value, (nenv,)) for value in (reset, selected))
    if reset.dtype != bool or selected.dtype != bool:
        raise ValueError('expected boolean reset and selection')
    live = valid & (selected & ~reset & (params[:, 0] > 0))[:, None]
    if ((target[live] < 0) | (target[live] >= nbody)).any():
        raise ValueError('invalid event target')
    if history is None:
        history = History(body_id, np.zeros_like(body_id, np.float32), np.zeros_like(body_id, np.float32),
                          np.zeros_like(dynamic))
    old = history.body_id
    if (old.ndim != 2 or old.shape[0] != nenv or old.dtype.kind not in 'iu'
            or any(field.shape != old.shape for field in history[1:]) or history.asleep.dtype != bool
            or history.activity.dtype != np.float32 or history.quiet_time.dtype != np.float32
            or (not selected.all() and old.shape != body_id.shape)
            or any(len(np.unique(row)) != old.shape[1] for row in old[~reset])):
        raise ValueError('inconsistent history')
    if not impulse.shape[1]:
        target = source_id = np.zeros((nenv, 1), np.int32)
        impulse = np.zeros((nenv, 1), np.float32)
        valid = np.zeros((nenv, 1), bool)
    program = build(G=G, nbody=nbody, nevent=impulse.shape[1], nold=old.shape[1])
    data = SimpleNamespace(nenv=nenv, bodies=np.stack((*_words(body_id), *_words(body_island), dynamic), axis=1),
                           events=np.stack((*_words(source_id), target.astype(np.int32), valid), axis=1),
                           impulse=impulse, params=params, control=np.stack((reset, selected), axis=1),
                           previous=np.stack((*_words(old), history.asleep), axis=1),
                           memory=np.stack((history.activity, history.quiet_time), axis=1))
    identity = np.empty((nenv, 2, nbody), np.int32)
    values = np.empty((nenv, 3, nbody), np.float32)
    masks = np.empty((nenv, 6, nbody), np.int32)
    batch = 128 * G
    for number, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for dst, src in zip((identity, values, masks), outputs, strict=True):
            chunk = dst[number * batch:(number + 1) * batch]
            chunk[:] = src.reshape(batch, *dst.shape[1:])[:len(chunk)]
    ids = np.ascontiguousarray(identity.transpose(0, 2, 1)).view(np.int64).reshape(body_id.shape)
    if masks[:, 5].any():
        raise ValueError('invalid inherited activity or time')
    if not np.isfinite(values[:, 2]).all():
        raise ValueError('nonfinite impulse load')
    state = History(ids.astype(body_id.dtype), values[:, 0], values[:, 1], masks[:, 0].astype(bool))
    return MemoryResult(state, values[:, 2], *(masks[:, index].astype(bool) for index in range(1, 5)))
