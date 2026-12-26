"""Grouped observation delivery from a fixed runtime packet table."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class PacketView(NamedTuple):
    observation: np.ndarray
    generation: np.ndarray
    sequence: np.ndarray
    sample_time: np.ndarray
    pending: np.ndarray
    seen: np.ndarray
    age: np.ndarray
    timed_out: np.ndarray
    accepted: np.ndarray
    duplicate: np.ndarray
    wrong_generation: np.ndarray
    incomplete: np.ndarray
    stale: np.ndarray
    pending_count: np.ndarray


BINDING = Binding('observation_packet_view',
                  ('values', 'present', 'packet_gen', 'packet_seq', 'sample', 'arrival', 'now', 'timeout',
                   'reset', *PacketView._fields[:6]), PacketView._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_BASE = 1 << 21


@dataclass(frozen=True)
class Layout:
    groups: int
    packets: int
    channels: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _pack(numbers):
    """Three little-endian planes, signed most significant digit for empty history."""
    return np.stack((numbers & (_BASE - 1), (numbers >> 21) & (_BASE - 1), numbers >> 42), axis=-2).astype(np.int32)


def _scalar_words(numbers):
    return _pack(numbers[..., None])[..., 0]


def _unpack(words):
    digits = words.astype(np.int64)
    return digits[..., 0] | (digits[..., 1] << 21) | (digits[..., 2] << 42)


def bind(values, present, generation, sequence, sample_time, arrival, now, timeout, state=None, *, reset_ids=()):
    if values.ndim != 4 or not values.shape[-1] or values.dtype != np.float32:
        raise ValueError('expected float32 grouped packets with channels')
    if present.shape != values.shape or present.dtype != np.bool_:
        raise ValueError('present must be a matching boolean mask')
    nenv, _, packets, channels = values.shape
    slots = values.shape[:3]
    shape = slots[:2]

    def ticks(name, raw, size):
        array = np.asarray(raw)
        if array.dtype.kind not in 'iu' or (array < 0).any() or (array > np.iinfo(np.int64).max).any():
            raise ValueError(f'invalid {name}')
        return np.broadcast_to(array.astype(np.int64, copy=False), size)

    meta = [ticks(name, raw, slots) for name, raw in zip(('generation', 'sequence', 'sample_time', 'arrival'),
                                                       (generation, sequence, sample_time, arrival), strict=True)]
    if (meta[2] > meta[3]).any():
        raise ValueError('sample_time cannot follow arrival')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be an integer vector')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(nenv, np.int32)
    reset[ids.astype(np.int64)] = 1
    history = []
    for index, (size, dtype, initial) in enumerate((((*shape, channels), np.float32, 0), ((nenv,), np.int64, 0),
                                                    (shape, np.int64, -1), (shape, np.int64, -1),
                                                    (slots, bool, True), (slots, bool, False))):
        item = np.full(size, initial, dtype) if state is None else state[index]
        if item.shape != size or item.dtype != dtype:
            raise ValueError('state does not match packet table')
        history.append(item)
    held, episode, last, stamp, pending, seen = history
    if not packets:
        values = np.zeros((*shape, 1, channels), np.float32)
        present = np.zeros(values.shape, bool)
        meta = [np.zeros((*shape, 1), np.int64)] * 4
        pending = seen = np.zeros((*shape, 1), bool)
    return _Data(nenv, np.float32, values, present, *map(_pack, meta), _scalar_words(ticks('now', now, (nenv,))),
                 _scalar_words(ticks('timeout', timeout, shape)), reset, held, _scalar_words(episode),
                 _scalar_words(last), _scalar_words(stamp), pending, seen, np.empty((*shape, 3), np.int32),
                 np.empty(shape, bool), *(np.empty(shape, np.int64) for _ in range(6)))


def result(data, packets):
    return PacketView(data.observation, _unpack(data.generation), _unpack(data.sequence), _unpack(data.sample_time),
                      data.pending[..., :packets], data.seen[..., :packets], _unpack(data.age),
                      *(getattr(data, name) for name in BINDING.writes[7:]))


def _execute(slots, ops):
    for instruction in ops:
        op, dest, source, _ = instruction
        if op == 'expand':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, source)
            for axis in (2, 3):
                if src.shape[axis] != dst.shape[axis]:
                    src = src.broadcast(axis, dst.shape[axis])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _expand(cx, source, rows, width):
    dest = cx.temp(rows, width)
    cx.ops.append(('expand', dest.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return dest


def _compare(cx, left, right, width=1, slot=None):
    """Signed difference of the highest unequal digit, optionally versus one slot."""
    for digit in range(3):
        plane = left.cols(digit * width, width)
        other = right.cols(digit * width + slot if slot is not None else digit)
        expanded = other if other.shape == plane.shape else _expand(cx, other, *plane.shape)
        delta = cx.binary('sub', plane, expanded)
        if expanded is not other:
            cx.release(expanded)
        if digit == 0:
            difference = delta
        else:
            cx.issue('copy_if', difference, delta, delta)
            cx.release(delta)
    return difference


def _adjust(cx, left, right, increment=False):
    """Add a reset bit or subtract a timestamp with exact digit carry/borrow."""
    dest = cx.temp(*left.shape)
    carry = right if increment else None
    for digit in range(3):
        part = dest.cols(digit)
        if increment:
            cx.issue('add', part, left.cols(digit), carry)
        else:
            cx.issue('sub', part, left.cols(digit), right.cols(digit))
            if carry is not None:
                cx.issue('sub', part, part, carry)
        if digit:
            cx.release(carry)
        if digit < 2:
            carry = cx.binary('ge', part, _BASE) if increment else cx.binary('lt', part, 0)
            correction = cx.binary('scale', carry, -_BASE if increment else _BASE)
            cx.issue('add', part, part, correction)
            cx.release(correction)
    return dest


def _winner(cx, slot, packets, seen, eligible, best, stamp, held, distinct, accepted):
    fields = cx.fields
    groups, channels = held.shape
    arrival, sequence = fields['arrival'], fields['packet_seq']
    order = _compare(cx, arrival, arrival, packets, slot)
    earlier = cx.temp(groups, packets)
    cx.issue('lt', earlier, order, 0)
    if slot:
        cx.issue('le', earlier.cols(0, slot), order.cols(0, slot), 0)
    unequal = _compare(cx, sequence, sequence, packets, slot)
    zero = cx.temp(groups, packets)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', earlier, zero, unequal)
    cx.issue('mul', earlier, earlier, seen)
    repeats = cx.temp(groups, 1)
    cx.issue('sum_cols', repeats, earlier)
    candidate = cx.binary('greater', eligible.cols(slot), repeats)
    cx.issue('add', distinct, distinct, candidate)
    for tile in (order, earlier, unequal, zero, repeats):
        cx.release(tile)
    number = cx.temp(groups, 3)
    for digit in range(3):
        cx.issue('copy', number.cols(digit), sequence.cols(digit * packets + slot))
    newer = _compare(cx, number, best)
    cx.issue('ge', newer, newer, 1)
    cx.issue('mul', newer, newer, candidate)
    cx.issue('copy_if', accepted, newer, newer)
    for digit in range(3):
        cx.issue('copy_if', best.cols(digit), number.cols(digit), newer)
        cx.issue('copy_if', stamp.cols(digit), fields['sample'].cols(digit * packets + slot), newer)
    mask = _expand(cx, newer, groups, channels)
    cx.issue('copy_if', held, fields['values'].cols(slot * channels, channels), mask)
    for tile in (candidate, number, newer, mask):
        cx.release(tile)


def emit(cx, model):
    fields = cx.fields
    groups, packets, channels = model.groups, max(1, model.packets), model.channels
    episode = _adjust(cx, fields['generation'], fields['reset'], True)
    keep = cx.binary('lt', fields['reset'], 1)
    held = cx.select(_expand(cx, keep, groups, channels), fields['observation'], 0.)
    history = _expand(cx, keep, groups, 3)
    best, stamp = cx.temp(groups, 3), cx.temp(groups, 3)
    for tile in (best, stamp):
        cx.issue('fill', tile.cols(0, 2), tile.cols(0, 2), _BASE - 1)
        cx.issue('fill', tile.cols(2), tile.cols(2), -1.)
    cx.issue('copy_if', best, fields['sequence'], history)
    cx.issue('copy_if', stamp, fields['sample_time'], history)
    future = _compare(cx, fields['arrival'], fields['now'], packets)
    cx.issue('ge', future, future, 1)
    pending = cx.binary('mul', fields['pending'], future)
    due = cx.binary('sub', fields['pending'], pending)
    mismatch = _compare(cx, fields['packet_gen'], episode, packets)
    wrong = cx.select(mismatch, due, 0.)
    current = cx.binary('sub', due, wrong)
    finite = cx.binary('mask_bits', fields['values'], 0x7f800000)
    cx.issue('lt', finite, finite, float('inf'))
    cx.issue('mul', finite, finite, fields['present'])
    eligible = cx.temp(groups, packets)
    for slot in range(packets):
        cx.issue('min_cols', eligible.cols(slot), finite.cols(slot * channels, channels))
    cx.issue('mul', eligible, eligible, current)
    incomplete = cx.binary('sub', current, eligible)
    seen = cx.binary('mul', fields['seen'], _expand(cx, keep, groups, packets))
    cx.issue('copy_if', seen, eligible, eligible)
    distinct, accepted = cx.temp(groups, 1), cx.temp(groups, 1)
    for tile in (distinct, accepted):
        cx.issue('fill', tile, tile, 0.)
    for slot in range(packets):
        _winner(cx, slot, packets, seen, eligible, best, stamp, held, distinct, accepted)
    count, bad, missing, waiting = (cx.temp(groups, 1) for _ in range(4))
    for total, mask in ((count, eligible), (bad, wrong), (missing, incomplete), (waiting, pending)):
        cx.issue('sum_cols', total, mask)
    duplicate = cx.binary('sub', count, distinct)
    stale = cx.binary('sub', distinct, accepted)
    valid = cx.binary('ge', best.cols(2), 0)
    age = _adjust(cx, _expand(cx, fields['now'], groups, 3), stamp)
    cx.issue('mul', age, age, _expand(cx, valid, groups, 3))
    fresh = _compare(cx, age, fields['timeout'])
    cx.issue('lt', fresh, fresh, 0)
    cx.issue('mul', fresh, fresh, valid)
    timed_out = cx.binary('lt', fresh, 1)
    outputs = [held]
    for source in (episode, best, stamp, pending, seen, age, timed_out, accepted, duplicate, bad, missing,
                   stale, waiting):
        dest = cx.temp(*source.shape, nl.int32)
        cx.issue('copy', dest, source)
        outputs.append(dest)
    return outputs


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    packets, channels = max(1, model.packets), model.channels
    widths = (packets * channels, packets * channels, *([3 * packets] * 4), 3, 3, 1, channels, 3, 3, 3,
              packets, packets)
    types = []
    for name, width in zip(BINDING.reads, widths, strict=True):
        rows = 1 if name in ('now', 'generation', 'reset') else model.groups
        real = name in ('values', 'observation')
        types.append(np.float32 if real else np.int32)
        cx.fields[name] = cx.temp(rows, width, nl.float32 if real else nl.int32)
    for name in ('sequence', 'sample_time', 'sample'):
        cx.fields[name] = cx.binary('copy', cx.fields[name])
    outputs = tuple(tile.slot for tile in emit(cx, model))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(types)
    cx.instructions['DMA'] = count + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def deliver(values, present, packet_gen, packet_seq, sample, arrival, now, timeout, reset, observation,
                generation, sequence, sample_time, pending, seen):
        inputs = (values, present, packet_gen, packet_seq, sample, arrival, now, timeout, reset, observation,
                  generation, sequence, sample_time, pending, seen)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        out = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=out[index], src=slots[outputs[index]])
        return (out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9], out[10], out[11],
                out[12], out[13])

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        deliver, shapes[:count], tuple(types))


def observation_packet_view(values, present, generation, sequence, sample_time, arrival, now, timeout, state=None,
                            *, reset_ids=()):
    data = bind(values, present, generation, sequence, sample_time, arrival, now, timeout, state, reset_ids=reset_ids)
    model = Layout(*values.shape[1:])
    updated, _ = _conv.run_segment(model, data, BINDING.segment)
    return result(updated, model.packets)
