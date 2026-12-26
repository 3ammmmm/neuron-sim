"""One resident transition for editable float32 action timelines."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class ActionView(NamedTuple):
    ctrl: np.ndarray
    valid: np.ndarray
    index: np.ndarray
    completed: np.ndarray
    remaining: np.ndarray
    progress: np.ndarray


_STATE = ('records', 'length', 'time', 'backup', 'saved_length', 'saved_cut')
_NEXT = tuple('next_' + name for name in _STATE)
BINDING = Binding('view_action_chunks',
                  (*_STATE, 'stamp', 'incoming', 'steps', 'advance', 'edit', 'cancel', 'undo', 'reset'),
                  (*_NEXT, *ActionView._fields, 'invalid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTS = {'length', 'saved_length', 'next_length', 'next_saved_length', 'steps', 'advance', 'edit', 'cancel',
         'undo', 'reset', 'valid', 'index', 'completed', 'invalid'}


def _masked_copy(cx, dst, src, mask, ones):
    expanded = cx.binary('mul_rows', ones.rows(0, dst.shape[0]), mask)
    cx.issue('copy_if', dst, src, expanded)
    cx.release(expanded)


def _splice(cx, count, width, cut, ones):
    fields = cx.fields
    records, incoming = fields['records'], fields['incoming']
    proposal = cx.binary('fill', records, 0.)
    suffix = cx.binary('fill', records, 0.)
    keep = cx.binary('fill', cut, 0.)
    edge = cx.binary('copy', cut)
    max_time = cx.binary('fill', cut, float(np.finfo(np.float32).max))
    for slot in range(count):
        old = records.rows(slot * width, width)
        kept = proposal.rows(slot * width, width)
        used = cx.binary('ge', fields['length'], slot + 1)
        earlier = cx.binary('greater', cut, old.rows(0, 1))
        cx.issue('mul', earlier, earlier, used)
        cx.issue('add', keep, keep, earlier)
        _masked_copy(cx, kept, old, earlier, ones)
        end = kept.rows(1, 1)
        split = cx.binary('greater', end, cut)
        cx.issue('copy_if', end, cut, split)
        for tile in (used, earlier, split):
            cx.release(tile)

        request = incoming.rows(slot * (width - 1), width - 1)
        new = suffix.rows(slot * width, width)
        active = cx.binary('ge', fields['steps'], slot + 1)
        cx.issue('copy_if', new.rows(0, 1), edge, active)
        stop = cx.binary('add', edge, request.rows(0, 1))
        increasing = cx.binary('greater', stop, edge)
        bad = cx.binary('sub', active, increasing)
        overflow = cx.binary('greater', stop, max_time)
        cx.issue('add', bad, bad, overflow)
        cx.issue('mul', bad, bad, active)
        cx.issue('add', fields['invalid'], fields['invalid'], bad)
        cx.issue('copy_if', new.rows(1, 1), stop, active)
        if width > 2:
            _masked_copy(cx, new.rows(2, width - 2), request.rows(1, width - 2), active, ones)
        for tile in (edge, active, increasing, bad, overflow):
            cx.release(tile)
        edge = stop
    cx.release(edge)
    cx.release(max_time)
    for first in range(count):
        match = cx.binary('ge', keep, first)
        upper = cx.binary('le', keep, first)
        cx.issue('mul', match, match, upper)
        size = (count - first) * width
        _masked_copy(cx, proposal.rows(first * width, size), suffix.rows(0, size), match, ones)
        cx.release(match)
        cx.release(upper)
    cx.release(suffix)
    cx.issue('add', keep, keep, fields['steps'])
    return proposal, keep


def _view(cx, count, width, ones):
    fields = cx.fields
    now, length = fields['next_time'], fields['next_length']
    valid, completed = fields['valid'], fields['completed']
    current = cx.temp(width, 1)
    for tile in (current, valid, completed):
        cx.issue('fill', tile, tile, 0.)
    for slot in range(count):
        record = fields['next_records'].rows(slot * width, width)
        used = cx.binary('ge', length, slot + 1)
        future = cx.binary('greater', record.rows(0, 1), now)
        live = cx.binary('greater', record.rows(1, 1), now)
        cx.issue('mul', live, live, used)
        ended = cx.binary('sub', used, live)
        cx.issue('add', completed, completed, ended)
        cx.issue('mul', future, future, live)
        cx.issue('sub', live, live, future)
        cx.issue('add', valid, valid, live)
        _masked_copy(cx, current, record, live, ones)
        for tile in (used, future, live, ended):
            cx.release(tile)
    cx.issue('fill', fields['index'], fields['index'], -1.)
    cx.issue('copy_if', fields['index'], completed, valid)
    if width > 2:
        cx.issue('copy', fields['ctrl'], current.rows(2, width - 2))
    else:
        cx.issue('fill', fields['ctrl'], fields['ctrl'], 0.)
    begin, end = current.rows(0, 1), current.rows(1, 1)
    instant = cx.select(valid, now, 0.)
    cx.issue('sub', fields['remaining'], end, instant)
    elapsed = cx.binary('sub', instant, begin)
    duration = cx.binary('sub', end, begin)
    safe = cx.select(valid, duration, 1.)
    ratio = prim_recip.emit_div(cx, elapsed, safe)
    cx.issue('copy', fields['progress'], ratio)
    for tile in (current, instant, elapsed, duration, safe, ratio):
        cx.release(tile)


def emit(cx, capacity, nu):
    """Apply a request, update the undo slot, then read the resulting clock."""
    fields = cx.fields
    count, width = max(1, capacity), nu + 2
    edit, undo, reset = fields['edit'], fields['undo'], fields['reset']
    zero = cx.binary('fill', edit, 0.)
    absent = cx.binary('fill', edit, -1.)
    ones = cx.binary('fill', fields['records'], 1.)
    cut = cx.select(fields['cancel'], fields['time'], fields['stamp'])
    now = fields['next_time']
    cx.issue('copy', now, fields['time'])
    cx.issue('copy_if', now, fields['stamp'], fields['advance'])
    cx.issue('copy_if', now, zero, reset)
    check = cx.select(edit, cut, now)
    cx.issue('copy_if', check, fields['saved_cut'], undo)
    cx.issue('copy_if', check, fields['time'], reset)
    cx.issue('greater', fields['invalid'], fields['time'], check)
    cx.release(check)
    proposal, size = _splice(cx, count, width, cut, ones)
    overflow = cx.binary('ge', size, capacity + 1)
    cx.issue('add', fields['invalid'], fields['invalid'], overflow)
    discard = cx.binary('add', undo, reset)
    for name, replacement, clear in (('length', size, zero), ('saved_length', fields['length'], zero),
                                     ('saved_cut', cut, absent)):
        dest = fields['next_' + name]
        cx.issue('copy', dest, fields[name])
        cx.issue('copy_if', dest, replacement, edit)
        cx.issue('copy_if', dest, clear, reset if name == 'length' else discard)
    cx.issue('copy_if', fields['next_length'], fields['saved_length'], undo)
    empty = cx.binary('fill', ones, 0.)
    records, backup = fields['next_records'], fields['next_backup']
    cx.issue('copy', records, fields['records'])
    _masked_copy(cx, records, proposal, edit, ones)
    _masked_copy(cx, records, fields['backup'], undo, ones)
    _masked_copy(cx, records, empty, reset, ones)
    cx.issue('copy', backup, fields['backup'])
    _masked_copy(cx, backup, fields['records'], edit, ones)
    _masked_copy(cx, backup, empty, discard, ones)
    for tile in (proposal, size, overflow, empty, discard, cut, zero, absent):
        cx.release(tile)
    _view(cx, count, width, ones)
    cx.release(ones)


def build(m=None, G=1, *, capacity=None, nu=None):
    if m is not None:
        capacity = m.capacity if capacity is None else capacity
        return m.cache((__name__, G, capacity), lambda: build(G=G, capacity=capacity, nu=m.nu))
    if any(type(size) is not int or size < 0 for size in (capacity, nu)):
        raise ValueError('expected nonnegative integer capacity and nu')
    cx = _conv.Context(G)
    count = max(1, capacity)
    sizes = dict.fromkeys(('records', 'backup', 'next_records', 'next_backup'), count * (nu + 2))
    sizes.update(incoming=count * (nu + 1), ctrl=max(nu, 1))
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(sizes.get(name, 1), 1)
    emit(cx, capacity, nu)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    inputs = tuple(np.int32 if name in _INTS else np.float32 for name in BINDING.reads)
    outputs = tuple((cx.fields[name].slot, nl.int32 if name in _INTS else nl.float32) for name in BINDING.writes)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(records, length, time, backup, saved_length, saved_cut, stamp, incoming, steps,
               advance, edit, cancel, undo, reset):
        args = (records, length, time, backup, saved_length, saved_cut, stamp, incoming, steps,
                advance, edit, cancel, undo, reset)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for number, arg in enumerate(args):
            nisa.dma_copy(dst=slots[number], src=arg)
        _conv.execute_ops(slots, ops)
        result = []
        for number, dtype in outputs:
            out = nl.ndarray(shapes[number], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[number])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


class ActionChunks:
    """Float32 timelines. Commit only if every physical batch accepted the request."""

    def __init__(self, nenv, capacity, nu, dtype=np.float32):
        if np.dtype(dtype) != np.float32:
            raise TypeError('kernel simulation requires float32')
        self.capacity, self.nu = capacity, nu
        self.kernel = build(capacity=capacity, nu=nu)
        self.records = np.zeros((nenv, max(1, capacity), nu + 2), np.float32)
        self.backup = np.zeros_like(self.records)
        self.length = np.zeros(nenv, np.int64)
        self.saved_length = np.zeros_like(self.length)
        self.time = np.zeros(nenv, np.float32)
        self.saved_cut = np.full(nenv, -1., np.float32)

    @property
    def start(self):
        return self.records[:, :self.capacity, 0]

    @property
    def end(self):
        return self.records[:, :self.capacity, 1]

    @property
    def ctrl(self):
        return self.records[:, :self.capacity, 2:]

    def _run(self, operation, env_ids, stamp=None, ctrl=None, durations=None):
        ids = np.asarray(env_ids)
        nenv = self.time.size
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or np.unique(ids).size != ids.size:
            raise ValueError('expected distinct integer environment IDs')
        if (ids < 0).any() or (ids >= nenv).any():
            raise IndexError('environment ID outside batch')
        ids = ids.astype(np.int64, copy=False)
        masks = {name: np.zeros(nenv, np.int32) for name in ('advance', 'edit', 'cancel', 'undo', 'reset')}
        masks[operation][ids] = 1
        if operation == 'cancel':
            masks['edit'][ids] = 1
        times = np.zeros_like(self.time)
        incoming = np.zeros((nenv, max(1, self.capacity), self.nu + 1), np.float32)
        steps = np.zeros(nenv, np.int32)
        if operation in ('advance', 'edit'):
            stamp = np.asarray(stamp, np.float32)
            if stamp.shape != ids.shape or not np.isfinite(stamp).all():
                raise ValueError('expected one finite time per row')
            times[ids] = stamp
        if operation == 'edit':
            spans, values = np.asarray(durations, np.float32), np.asarray(ctrl)
            if spans.ndim != 2 or spans.shape[0] != ids.size or not np.isfinite(spans).all() or (spans <= 0).any():
                raise ValueError('expected positive finite durations')
            if values.shape != (*spans.shape, self.nu) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError('expected finite float32 controls')
            size = spans.shape[1]
            if ids.size and size > self.capacity:
                raise ValueError('episode timeline exceeds capacity')
            if ids.size:
                steps[ids] = size
                incoming[ids, :size, 0] = spans
                incoming[ids, :size, 1:] = values
        state = [getattr(self, name) for name in _STATE]
        outputs = [np.empty_like(value) for value in state]
        data = _Data(nenv, np.float32, *state, times, incoming, steps, *masks.values(), *outputs,
                     np.empty((nenv, max(1, self.nu)), np.float32), np.empty(nenv, bool),
                     np.empty_like(self.length), np.empty_like(self.length), np.empty_like(times),
                     np.empty_like(times), np.empty_like(steps))
        result = self.kernel.simulate(data)
        if result.invalid.any():
            raise ValueError('invalid timeline transition, expired undo or capacity exceeded')
        for name in _STATE:
            setattr(self, name, getattr(result, 'next_' + name))
        return ActionView(result.ctrl[:, :self.nu], result.valid, result.index, result.completed,
                          result.remaining, result.progress)

    def replace(self, env_ids, start, ctrl, durations):
        self._run('edit', env_ids, start, ctrl, durations)

    def cancel(self, env_ids):
        self._run('cancel', env_ids)

    def undo(self, env_ids):
        self._run('undo', env_ids)

    def reset(self, env_ids):
        self._run('reset', env_ids)


def view_action_chunks(chunks, time) -> ActionView:
    return chunks._run('advance', np.arange(chunks.time.size), time)
