"""One device commit of duration-weighted, per-island sleep state."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding

BINDING = Binding('sleep_hysteresis', ('labels', 'control', 'values', 'samples', 'durations', 'params', 'status'),
                  ('body_island', 'control', 'values', 'samples', 'durations', 'flags'))


class HysteresisState(NamedTuple):
    body_island: np.ndarray
    samples: np.ndarray
    durations: np.ndarray
    head: np.ndarray
    count: np.ndarray
    elapsed: np.ndarray
    asleep: np.ndarray


class HysteresisResult(NamedTuple):
    state: HysteresisState
    mean: np.ndarray
    wake: np.ndarray
    flags: np.ndarray


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'xor':
            other = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif op == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'rotate':
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _issue(cx, op, dst, src, other=None):
    operand = other.ref() if isinstance(other, _conv.Tile) else other
    cx.ops.append((op, dst.ref(), src.ref(), operand))
    cx.instructions['Vector'] += 1
    return dst


def _invalid(cx, value):
    exponent = cx.temp(*value.shape, nl.int32)
    cx.issue('mask_bits', exponent, value, 0x7f800000)
    invalid = cx.binary('ge', exponent, 0x7f800000)
    cx.release(exponent)
    negative = cx.binary('lt', value, 0.)
    cx.issue('add', invalid, invalid, negative)
    cx.release(negative)
    return invalid


def _islands(cx, old, labels, activity, asleep, wake, fault):
    bodies = labels.shape[0]
    op = cx.binary
    bad = op('add', _invalid(cx, activity), op('lt', labels, -1))
    forced = op('add', bad, wake)
    stopped = op('copy', forced)
    peak = op('copy', activity)
    merged = op('fill', activity, 0.)
    grouped, inherited = op('ge', labels, 0), op('ge', old, 0)
    diff = cx.temp(bodies, 1, nl.int32)
    member, parent, candidate, mask = (cx.temp(bodies, 1) for _ in range(4))
    for index in range(bodies):
        cx.issue('add', fault, fault, bad.rows(index, 1))
        for field, valid, result in ((labels, grouped, member), (old, inherited, parent)):
            _issue(cx, 'xor', diff, field, field.rows(index, 1))
            _issue(cx, 'equal', result, diff, 0)
            cx.issue('mul', result, result, valid)
        diagonal = member.rows(index, 1)
        cx.issue('fill', diagonal, diagonal, 0.)
        cx.issue('lt', mask, parent, 1.)
        cx.issue('mul', mask, mask, member)
        cx.issue('add', merged, merged, mask)
        _issue(cx, 'expand', candidate, asleep.rows(index, 1))
        cx.issue('sub', candidate, candidate, asleep)
        cx.issue('mul', mask, candidate, candidate)
        _issue(cx, 'expand', candidate, forced.rows(index, 1))
        cx.issue('add', mask, mask, candidate)
        cx.issue('mul', mask, mask, member)
        cx.issue('add', stopped, stopped, mask)
        _issue(cx, 'expand', candidate, activity.rows(index, 1))
        cx.issue('greater', mask, candidate, peak)
        cx.issue('mul', mask, mask, member)
        cx.issue('copy_if', peak, candidate, mask)
    for tile in (bad, forced, grouped, inherited, diff, member, parent, candidate, mask):
        cx.release(tile)
    return stopped, merged, peak


def _total(cx, ring, head):
    """Rotate a scratch copy by the bits of next-write index, then sum oldest first."""
    bodies, capacity = ring.shape
    current = ring
    mask = cx.temp(bodies, 1, nl.int32)
    for power in range((capacity - 1).bit_length()):
        shift = 1 << power
        cx.issue('mask_bits', mask, head, shift)
        rotated = cx.binary('copy', current)
        width = capacity - shift
        _issue(cx, 'rotate', rotated.cols(0, width), current.cols(shift, width), mask)
        _issue(cx, 'rotate', rotated.cols(width, shift), current.cols(0, shift), mask)
        if current is not ring:
            cx.release(current)
        current = rotated
    cx.release(mask)
    total = cx.binary('copy', current.cols(0))
    for slot in range(1, capacity):
        cx.issue('add', total, total, current.cols(slot))
    if current is not ring:
        cx.release(current)
    return total


def _window(cx, samples, durations, head, count, clear, active, peak, step):
    bodies, capacity = samples.shape
    zero, write = cx.temp(bodies, 1), cx.temp(bodies, 1)
    empty = cx.temp(bodies, 1, nl.int32)
    cx.issue('fill', empty, empty, 0)
    cx.issue('fill', zero, zero, 0.)
    for cursor in (head, count):
        cx.issue('copy_if', cursor, empty, clear)
    for slot in range(capacity):
        _issue(cx, 'equal', write, head, slot)
        cx.issue('mul', write, write, active)
        for ring, value in ((samples, peak), (durations, step)):
            cell = ring.cols(slot)
            cx.issue('copy_if', cell, zero, clear)
            cx.issue('copy_if', cell, value, write)
    cx.issue('add', head, head, active)
    cx.issue('ge', write, head, capacity)
    cx.issue('copy_if', head, empty, write)
    cx.release(empty)
    cx.issue('lt', write, count, capacity)
    cx.issue('mul', write, write, active)
    cx.issue('add', count, count, write)
    cx.release(write)
    cx.release(zero)
    weight = _total(cx, durations, head)
    weighted = cx.binary('mul', samples, durations)
    total = _total(cx, weighted, head)
    cx.release(weighted)
    inverse = prim_recip.emit_recip_or(cx, weight, active, 0., steps=0,
                                       seed=lambda ctx, value: ctx.binary('recip_exact', value))
    mean = cx.binary('mul', total, inverse)
    for tile in (inverse, weight, total):
        cx.release(tile)
    return mean


def emit(cx, labels, control, values, samples, durations, params, status):
    """Commit in place to owned SBUF rings, control and values; return physical outputs."""
    bodies = labels.shape[0]
    op = cx.binary
    old, current = labels.cols(0), labels.cols(1)
    head, count, asleep, wake = (control.cols(index) for index in range(4))
    elapsed, activity = values.cols(0), values.cols(1)
    reset, flags = status.cols(0), status.cols(1)
    bad_env = op('le', params.cols(0), 0.)
    ordered = op('greater', params.cols(2), params.cols(1))
    cx.issue('add', bad_env, bad_env, op('lt', ordered, 1.))
    for index in range(5):
        bad = _invalid(cx, params.cols(index))
        cx.issue('add', bad_env, bad_env, bad)
        cx.release(bad)
    fault = op('copy', bad_env)
    stopped, merged, peak = _islands(cx, old, current, activity, asleep, wake, fault)
    flagged = cx.temp(1, 1, nl.int32)
    cx.issue('or_mask', flagged, flags, 1 << bit('BAD_STATE'))
    cx.issue('copy_if', flags, flagged, fault)

    def expand(field):
        return _issue(cx, 'expand', cx.temp(bodies, 1), field)

    cx.issue('add', stopped, stopped, expand(op('add', bad_env, reset)))
    active = op('lt', stopped, 1.)
    clear = op('add', stopped, merged)
    step, low, high, entry, departure = (expand(params.cols(index)) for index in range(5))
    mean = _window(cx, samples, durations, head, count, clear, active, peak, step)
    cx.issue('copy', activity, mean)
    failed = cx.select(asleep, op('greater', high, mean), op('greater', mean, low))
    qualifying = op('mul', active, op('lt', failed, 1.))
    timer = op('add', cx.select(op('lt', clear, 1.), elapsed, 0.), step)
    limit = cx.select(asleep, departure, entry)
    pending = op('greater', limit, timer)
    switch = op('mul', qualifying, op('lt', pending, 1.))
    cx.issue('copy', elapsed, cx.select(op('mul', qualifying, pending), timer, 0.))
    event = op('add', op('ge', stopped, 1.), op('mul', asleep, switch))
    cx.issue('copy', wake, event)
    next_bit = cx.select(switch, op('lt', asleep, 1.), op('copy', asleep))
    cx.issue('mul', asleep, active, next_bit)
    return current, control, values, samples, durations, flags


def build(m=None, G=1, *, nbody=None, capacity):
    if nbody is None:
        nbody = m.nbody
    if min(nbody, capacity) < 1:
        raise ValueError('positive body count and capacity required')
    cx = _conv.Context(G)
    inputs = (cx.temp(nbody, 2, nl.int32), cx.temp(nbody, 4, nl.int32), cx.temp(nbody, 2),
              cx.temp(nbody, capacity), cx.temp(nbody, capacity), cx.temp(1, 5), cx.temp(1, 2, nl.int32))
    outputs = tuple(tile.ref() for tile in emit(cx, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(labels, control, values, samples, durations, params, status):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((labels, control, values, samples, durations, params, status)):
            nisa.dma_copy(dst=slots[num], src=field)
        _execute(slots, ops)
        results = []
        for ref in outputs:
            src = _conv._view(slots, ref)
            result = nl.ndarray(src.shape, dtype=dtypes[ref[0]], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=src)
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:7], (np.int32, np.int32, np.float32, np.float32, np.float32,
                                             np.float32, np.int32))


def run(state, body_island, activity, dt, enter_threshold, exit_threshold, enter_duration, exit_duration,
        wake, *, reset=None, flags=None, G=1):
    """Advance an explicit float32 state; only packing and batch slicing run on the host."""
    nenv, nbody = activity.shape
    capacity = state.samples.shape[-1]
    if reset is None:
        reset = np.zeros(nenv, bool)
    if flags is None:
        flags = np.zeros(nenv, np.int32)
    for field in (body_island, state.body_island, state.head, state.count, state.elapsed, state.asleep, wake):
        if field.shape != activity.shape:
            raise ValueError('inconsistent body shapes')
    if state.samples.shape != (nenv, nbody, capacity) or state.durations.shape != state.samples.shape:
        raise ValueError('inconsistent window shapes')
    if any(field.dtype != np.float32 for field in (activity, state.elapsed, state.samples, state.durations)):
        raise ValueError('float32 state and activity required')
    if reset.shape != (nenv,) or flags.shape != (nenv,) or flags.dtype != np.int32:
        raise ValueError('expected per-environment reset and int32 flags')
    if any(field.dtype != np.bool_ for field in (state.asleep, wake, reset)):
        raise ValueError('boolean masks required')
    for field in (body_island, state.body_island, state.head, state.count):
        if field.dtype.kind != 'i' or (field < -2**31).any() or (field >= 2**31).any():
            raise ValueError('expected signed indices representable in int32')
    params = [np.broadcast_to(np.asarray(value, np.float32), (nenv,))
              for value in (dt, enter_threshold, exit_threshold, enter_duration, exit_duration)]
    data = SimpleNamespace(nenv=nenv, labels=np.stack((state.body_island, body_island), -1),
                           control=np.stack((state.head, state.count, state.asleep, wake), -1),
                           values=np.stack((state.elapsed, activity), -1), samples=state.samples,
                           durations=state.durations, params=np.stack(params, -1), status=np.stack((reset, flags), -1))
    program = build(G=G, nbody=nbody, capacity=capacity)
    arrays = [np.empty_like(field) for field in (body_island, data.control, data.values, state.samples,
                                                 state.durations, flags)]
    batch = 128 * G
    for index, inputs in enumerate(program.batches(data)):
        for array, result in zip(arrays, program.simulate_batch(*inputs), strict=True):
            part = array[index * batch:(index + 1) * batch]
            part[:] = result.reshape(batch, *array.shape[1:])[:len(part)]
    labels, control, values, samples, durations, flags = arrays
    updated = HysteresisState(labels, samples, durations, control[..., 0], control[..., 1], values[..., 0],
                              control[..., 2].astype(bool))
    return HysteresisResult(updated, values[..., 1], control[..., 3].astype(bool), flags)
