"""Simultaneous control bids with explicit lease and sequence history ports."""

from dataclasses import dataclass, field
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import launcher
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'view_control_ownership',
    ('now', 'reset', 'generation', 'sequence', 'source', 'lease', 'ctrl', 'safe_ctrl', 'packet', 'payload'),
    ('generation', 'sequence', 'source', 'lease', 'ctrl', 'reason'),
)
_Data = make_data_class((*BINDING.reads, 'reason'))
_REASONS = ('stale', 'expired', 'generation', 'lower_priority', 'tie', 'accepted')


@dataclass(frozen=True)
class OwnershipSpec:
    groups: int
    sources: int
    width: int
    slots: int
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


class OwnershipResult(NamedTuple):
    ctrl: np.ndarray
    source: np.ndarray
    priority: np.ndarray
    expires: np.ndarray
    generation: np.ndarray
    reason: tuple[str, ...]


def _words(values):
    """Little-endian radix 65536, signed most significant digit."""
    raw = np.ascontiguousarray(values, dtype='<i8').view('<u2').reshape(*values.shape, 4)
    digits = raw.astype(np.int32)
    digits[..., 3] = raw[..., 3].view('<i2')
    return digits


def _integers(digits):
    return digits.astype('<u2').view('<i8').reshape(digits.shape[:-1])


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError('expected an integer')
    if not -(1 << 63) <= int(value) < 1 << 63:
        raise ValueError('outside int64 range')
    return int(value)


class ControlOwnership:
    """Pack every arrival into its addressed mailbox; grow without dropping packets."""

    def __init__(self, safe_ctrl, nsource, *, slots=1):
        if safe_ctrl.ndim < 2 or safe_ctrl.dtype != np.float32 or not np.isfinite(safe_ctrl).all():
            raise ValueError('expected finite float32 controls')
        nenv, groups = safe_ctrl.shape[:2]
        sources, slots = _integer(nsource), _integer(slots)
        if min(sources, slots) < 1:
            raise ValueError('expected positive source and slot counts')
        self.spec = OwnershipSpec(max(1, groups), sources, max(1, prod(safe_ctrl.shape[2:])), slots)
        self._safe = safe_ctrl.copy()
        self._ctrl = safe_ctrl.copy()
        self._source = np.full((nenv, groups), -1, np.int64)
        self._lease = np.zeros((nenv, groups, 2), np.int64)
        self._sequence = np.full((nenv, groups, sources), -1, np.int64)
        self._generation = np.zeros(nenv, np.int64)
        self._now = np.zeros(nenv, np.int64)

    def bind(self, now, commands=(), *, reset_ids=()):
        nenv, groups, sources = self._sequence.shape
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or np.unique(ids).size != ids.size:
            raise ValueError('expected distinct integer reset IDs')
        if (ids < 0).any() or (ids >= nenv).any():
            raise IndexError('invalid reset ID')
        reset = np.zeros(nenv, np.int32)
        reset[ids.astype(np.int64)] = 1
        ticks = np.asarray(now)
        if ticks.shape not in ((), (nenv,)) or ticks.dtype.kind != 'i' or (ticks < 0).any():
            raise ValueError('expected nonnegative signed integer ticks')
        ticks = np.broadcast_to(ticks, (nenv,))
        if ((ticks < self._now) & (reset == 0)).any():
            raise ValueError('time moved backwards')
        if ((self._generation == np.iinfo(np.int64).max) & (reset != 0)).any():
            raise OverflowError('generation exhausted')

        counts, addresses, batch = {}, [], []
        for command in commands:
            env, group, src, generation, sequence, priority, expires = map(_integer, command[:-1])
            key = env, src, group
            if not (0 <= env < nenv and 0 <= group < groups and 0 <= src < sources):
                raise IndexError('command address out of range')
            ctrl = np.asarray(command[-1])
            if min(generation, sequence, expires) < 0 or ctrl.shape != self._safe.shape[2:] or (
                    ctrl.dtype != np.float32 or not np.isfinite(ctrl).all()):
                raise ValueError('invalid command')
            slot = counts.get(key, 0)
            counts[key] = slot + 1
            addresses.append((env, slot, src, group))
            batch.append(((generation, sequence, priority, expires), ctrl))

        spec = self.spec
        slots = max(counts.values(), default=0)
        if slots > spec.slots:
            self.spec = spec = OwnershipSpec(spec.groups, sources, spec.width, slots)
        shape = (nenv, spec.slots, sources, spec.groups)
        packet = np.zeros((*shape, 4), np.int64)
        payload = np.zeros((*shape, spec.width), np.float32)
        for address, (header, ctrl) in zip(addresses, batch, strict=True):
            packet[address] = header
            payload[address][:ctrl.size] = ctrl.ravel()

        def padded(values, shape):
            return values if values.size else np.zeros((nenv, *shape), values.dtype)

        data = _Data(nenv, np.float32, _words(ticks), reset, _words(self._generation),
                     _words(padded(self._sequence.swapaxes(1, 2), (sources, spec.groups))),
                     padded(self._source, (spec.groups,)).astype(np.int32),
                     _words(padded(self._lease, (spec.groups, 2))),
                     padded(self._ctrl, (spec.groups, spec.width)), padded(self._safe, (spec.groups, spec.width)),
                     _words(packet), payload, np.empty(shape, np.int32))
        return data, addresses

    def commit(self, data, addresses):
        groups = self._safe.shape[1]
        self._now = _integers(data.now)
        self._generation = _integers(data.generation)
        self._sequence = _integers(data.sequence).swapaxes(1, 2)[:, :groups]
        self._source = data.source[:, :groups].astype(np.int64)
        self._lease = _integers(data.lease)[:, :groups]
        self._ctrl = data.ctrl if self._safe.size else self._safe.copy()
        return OwnershipResult(self._ctrl.copy(), self._source.copy(), self._lease[..., 0].copy(),
                               self._lease[..., 1].copy(), self._generation.copy(),
                               tuple(_REASONS[data.reason[address]] for address in addresses))

    def step(self, now, commands=(), *, reset_ids=()):
        data, addresses = self.bind(now, commands, reset_ids=reset_ids)
        result = launcher.run_segment(self.spec, data, BINDING.segment, device='sim')
        return self.commit(result, addresses)


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'expand':
            dst, src = _conv._view(slots, dest), _conv._view(slots, left)
            nisa.tensor_copy(dst=dst, src=src.broadcast(right, dst.shape[right]), engine=nisa.vector_engine)
        elif op == 'equal':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, spec):
    """Reduce slots in parallel for all source/group rows, then fold sources in ID order."""
    fields = cx.fields
    groups, rows = spec.groups, spec.groups * spec.sources

    def fill(count, width, value=0, dtype=nl.float32):
        tile = cx.temp(count, width, dtype)
        cx.issue('fill', tile, tile, value)
        return tile

    def expand(tile, axis, size):
        shape = list(tile.shape)
        shape[axis - 2] = size
        dest = cx.temp(*shape, cx.dtypes[tile.slot])
        cx.ops.append(('expand', dest.ref(), tile.ref(), axis))
        cx.instructions['Vector'] += 1
        return dest

    def update(dest, src, mask):
        predicate = expand(mask, 3, dest.shape[1]) if dest.shape[1] > 1 else mask
        cx.issue('copy_if', dest, src, predicate)
        if predicate is not mask:
            cx.release(predicate)

    def equal(left, right):
        same = cx.temp(*left.shape)
        cx.ops.append(('equal', same.ref(), left.ref(), right.ref()))
        cx.instructions['Vector'] += 1
        if left.shape[1] == 1:
            return same
        result = cx.temp(left.shape[0], 1)
        cx.issue('min_cols', result, same)
        cx.release(same)
        return result

    def greater(left, right):
        higher = cx.binary('greater', left, right)
        different = cx.binary('greater', right, left)
        cx.issue('add', different, different, higher)
        result = cx.binary('copy', higher.cols(0))
        for digit in range(1, 4):
            update(result, higher.cols(digit), different.cols(digit))
        cx.release(higher)
        cx.release(different)
        return result

    generation = cx.temp(1, 4, nl.int32)
    carry = fields['reset']
    for digit in range(4):
        total = cx.binary('add', fields['generation'].cols(digit), carry)
        carry = cx.binary('ge', total, 65536)
        correction = cx.binary('scale', carry, 65536.)
        cx.issue('sub', generation.cols(digit), total, correction)

    current = expand(generation, 2, rows)
    now = expand(fields['now'], 2, rows)
    reset = expand(fields['reset'], 2, rows)
    sequence = fill(rows, 4, 65535, nl.int32)
    cx.issue('fill', sequence.cols(3), sequence.cols(3), -1)
    update(sequence, fields['sequence'], cx.binary('lt', reset, 1))
    selected = fill(rows, 1)
    terms = fill(rows, 8, dtype=nl.int32)
    controls = fill(rows, spec.width)
    reason = cx.temp(rows * spec.slots, 1, nl.int32)
    for slot in range(spec.slots):
        packet = fields['packet'].rows(slot * rows, rows)
        matches = equal(packet.cols(0, 4), current)
        fresh = greater(packet.cols(12, 4), now)
        invalid = cx.binary('lt', fresh, 1)
        update(invalid, fill(rows, 1, 2), cx.binary('lt', matches, 1))
        cx.issue('copy', reason.rows(slot * rows, rows), invalid)
        newer = greater(packet.cols(4, 4), sequence)
        cx.issue('greater', newer, newer, invalid)
        update(sequence, packet.cols(4, 4), newer)
        update(selected, fill(rows, 1, slot + 1), newer)
        update(terms, packet.cols(8, 8), newer)
        update(controls, fields['payload'].rows(slot * rows, rows), newer)

    live = greater(fields['lease'].cols(4, 4), now.rows(0, groups))
    cx.issue('greater', live, live, reset.rows(0, groups))
    source = fill(groups, 1, -1, nl.int32)
    lease = fill(groups, 8, dtype=nl.int32)
    ctrl = cx.binary('copy', fields['safe_ctrl'])
    for src in range(spec.sources):
        start = src * groups
        identity = fill(groups, 1, src, nl.int32)
        incumbent = equal(fields['source'], identity)
        cx.issue('mul', incumbent, incumbent, live)
        bid = terms.rows(start, groups)
        payload = controls.rows(start, groups)
        offered = cx.binary('ge', selected.rows(start, groups), 1)
        retain = cx.binary('greater', incumbent, offered)
        update(bid, fields['lease'], retain)
        update(payload, fields['ctrl'], retain)
        higher = greater(bid.cols(0, 4), lease.cols(0, 4))
        tied = equal(bid.cols(0, 4), lease.cols(0, 4))
        cx.issue('mul', tied, tied, incumbent)
        cx.issue('add', higher, higher, tied)
        cx.issue('add', higher, higher, cx.binary('lt', source, 0))
        cx.issue('add', offered, offered, retain)
        take = cx.binary('mul', offered, higher)
        update(source, identity, take)
        update(lease, bid, take)
        update(ctrl, payload, take)

    verdict = cx.temp(rows, 1, nl.int32)
    for src in range(spec.sources):
        priority = terms.rows(src * groups, groups).cols(0, 4)
        tied = equal(priority, lease.cols(0, 4))
        accepted = equal(source, fill(groups, 1, src, nl.int32))
        code = cx.binary('offset', tied, 3.)
        cx.issue('add', verdict.rows(src * groups, groups), code, accepted)
    for slot in range(spec.slots):
        update(reason.rows(slot * rows, rows), verdict, equal(selected, fill(rows, 1, slot + 1)))
    return generation, sequence, source, lease, ctrl, reason


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(spec, group):
    cx = _conv.Context(group)
    groups = spec.groups
    rows = groups * spec.sources
    packets = rows * spec.slots
    layout = ((1, 4), (1, 1), (1, 4), (rows, 4), (groups, 1), (groups, 8), (groups, spec.width),
              (groups, spec.width), (packets, 16), (packets, spec.width))
    for name, shape in zip(BINDING.reads, layout, strict=True):
        dtype = nl.float32 if name in ('ctrl', 'safe_ctrl', 'payload') else nl.int32
        cx.fields[name] = cx.temp(*shape, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, spec))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(layout)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def ownership(now, reset, generation, sequence, source, lease, ctrl, safe_ctrl, packet, payload):
        inputs = (now, reset, generation, sequence, source, lease, ctrl, safe_ctrl, packet, payload)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        out = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=out[index], src=slots[outputs[index]])
        return out[0], out[1], out[2], out[3], out[4], out[5]

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        ownership, shapes[:count], types)
