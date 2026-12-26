"""Fixed-capacity, asynchronous drive tracking on resident environment tiles."""

from collections import namedtuple
from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_tracking_view', ('controls', 'events', 'history'), ('history', 'records', 'invalid'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
CommandStats = namedtuple('CommandStats', 'time target duration absolute_error squared_error overshoot '
                          'arrival direction band_since')
TrackingState = namedtuple('TrackingState', 'time actual duration absolute_error squared_error overshoot '
                           'current pending')
TrackingView = namedtuple('TrackingView', 'state completed')


def _rows(tile):
    return [tile.rows(index, 1) for index in range(tile.shape[0])]


class _Scan:
    def __init__(self, cx):
        self.cx = cx
        self.op = cx.binary
        self.pick = cx.select
        self.drive, self.reset, self.band, self.hold, self.nan = _rows(cx.fields['controls'])
        self.zero = self.op('fill', self.drive, 0.)
        self.one = self.op('fill', self.drive, 1.)
        self.history = _rows(cx.fields['history'])
        self.invalid = cx.fields['invalid']
        cx.issue('copy', self.invalid, self.zero)
        for index, field in enumerate(self.history):
            self.put(field, self.nan if index in (0, 1, 13, 14, 15) else self.zero, self.reset)
        self.start, self.left = [self.op('copy', field) for field in self.history[:2]]

    def put(self, dest, value, mask):
        self.cx.issue('copy_if', dest, value, mask)

    def both(self, left, right):
        return self.op('mul', left, right)

    def invert(self, mask):
        return self.op('lt', mask, 1.)

    def gt(self, left, right):
        return self.op('greater', left, right)

    def finite(self, value):
        return self.op('lt', self.op('mask_bits', value, 0x7f800000), float('inf'))

    def inverse(self, value):
        return emit_recip(self.cx, self.pick(self.gt(self.op('abs', value), self.zero), value, 1.))

    def stream(self, rows, commands):
        stream = []
        for offset in range(0, len(rows), 3):
            identity, time, value = rows[offset:offset + 3]
            valid = self.invert(self.gt(self.op('abs', self.op('sub', identity, self.drive)), self.zero))
            if commands:
                self.put(valid, self.invert(self.reset), self.op('lt', identity, -1.))
            stream.append((valid, time, value))
        return stream

    def earliest(self, stream):
        found = self.op('copy', self.zero)
        time = self.op('copy', self.zero)
        value = self.op('copy', self.zero)
        for valid, stamp, data in stream:
            take = self.both(valid, self.invert(self.both(found, self.gt(stamp, time))))
            self.put(time, stamp, take)
            self.put(value, data, take)
            self.put(found, self.one, valid)
        return found, time, value

    def direction(self, error):
        return self.op('sub', self.gt(self.zero, error), self.gt(error, self.zero))

    def advance(self, enabled, end, right):
        op, pick = self.op, self.pick
        time, target, duration, absolute, squared, peak, arrival, direction, since = self.history[7:]
        known = self.finite(right)
        valid = self.both(enabled, known)
        right = pick(known, right, 0.)
        left_known = self.finite(self.left)
        start = pick(left_known, self.start, end)
        first = op('sub', pick(left_known, self.left, right), target)
        last = op('sub', right, target)
        dt = op('sub', end, start)
        self.put(direction, self.direction(first), self.both(valid, self.invert(self.finite(direction))))
        for error in (first, last):
            excess = op('mul', direction, error)
            self.put(peak, excess, self.both(valid, self.gt(excess, peak)))
        self.put(self.history[5], peak, self.both(valid, self.gt(peak, self.history[5])))
        delta = op('sub', last, first)
        inverse = self.inverse(delta)
        product = op('mul', first, last)
        left_sq, right_sq = op('mul', first, first), op('mul', last, last)
        square = op('scale', op('add', op('add', left_sq, product), right_sq), 1. / 3.)
        left_abs, right_abs = op('abs', first), op('abs', last)
        crossing = op('mul', op('add', left_sq, right_sq), op('abs', inverse))
        area = op('scale', pick(op('lt', product, 0.), crossing, op('add', left_abs, right_abs)), 0.5)
        for index, (field, change) in enumerate(zip((duration, absolute, squared),
                                                    (dt, op('mul', dt, area), op('mul', dt, square)), strict=True)):
            for dest in (field, self.history[2 + index]):
                self.put(dest, op('add', dest, change), valid)

        def boundary(error):
            edge = pick(op('lt', error, 0.), op('neg', self.band), self.band)
            return op('add', start, op('mul', dt, op('mul', op('sub', edge, first), inverse)))

        outside = self.gt(right_abs, self.band)
        entered = pick(self.gt(left_abs, self.band), boundary(first), pick(self.finite(since), since, start))
        exit_time = pick(outside, boundary(last), end)
        intersects = self.invert(self.both(self.gt(left_abs, self.band),
                                           self.both(outside, self.invert(op('lt', product, 0.)))))
        sustained = self.invert(self.gt(self.hold, op('sub', exit_time, entered)))
        confirm = self.both(self.both(valid, intersects), self.both(sustained, self.invert(self.finite(arrival))))
        self.put(arrival, op('sub', entered, time), confirm)
        self.put(since, pick(self.both(known, self.invert(outside)), entered, self.nan), enabled)

    def step(self, commands, samples, record):
        op, pick = self.op, self.pick
        time, actual = self.history[:2]
        active = self.history[6]
        has_cmd, when, target = self.earliest(commands)
        has_sample, end, right = self.earliest(samples)
        known = self.finite(time)
        self.put(self.invalid, self.one, self.both(known, self.both(has_cmd, self.gt(time, when))))
        self.put(self.invalid, self.one, self.both(known, self.both(has_sample, self.invert(self.gt(end, time)))))
        take = self.both(has_cmd, self.invert(self.both(has_sample, self.gt(when, end))))
        sample = self.both(has_sample, self.invert(take))
        at_start = self.both(known, self.invert(self.gt(when, time)))
        rewrite = self.both(take, pick(has_sample, self.one, at_start))
        pending = op('sub', take, rewrite)
        for valid, stamp, _ in commands:
            self.put(valid, self.zero, self.both(take, self.invert(self.gt(stamp, when))))
        remaining = sample
        for valid, stamp, _ in samples:
            consume = self.both(remaining, self.both(valid, self.invert(self.gt(stamp, end))))
            self.put(valid, self.zero, consume)
            remaining = op('sub', remaining, consume)
        endpoints = self.both(self.finite(actual), self.finite(right))
        origin = pick(known, time, 0.)
        fraction = op('mul', op('sub', when, origin), self.inverse(op('sub', end, origin)))
        base = pick(endpoints, actual, 0.)
        interp = op('add', base, op('mul', op('sub', pick(endpoints, right, 0.), base), fraction))
        value = pick(endpoints, interp, self.nan)
        value = pick(self.gt(end, when), value, right)
        value = pick(at_start, actual, value)
        stop, observed = pick(sample, end, when), pick(sample, right, value)
        move = op('add', sample, rewrite)
        self.advance(self.both(active, self.both(move, self.invert(self.both(rewrite, at_start)))), stop, observed)
        closed = self.both(rewrite, self.both(active, self.gt(when, self.history[7])))
        for dest, src in zip(record, [pending, when, target, closed, *self.history[7:]], strict=True):
            self.cx.issue('copy', dest, src)
        initial = self.both(at_start, self.finite(actual))
        error = op('sub', actual, target)
        inside = self.both(initial, self.invert(self.gt(op('abs', error), self.band)))
        arrival = pick(self.both(inside, op('le', self.hold, 0.)), self.zero, self.nan)
        new = [self.one, when, target, *([self.zero] * 4), arrival,
               pick(initial, self.direction(error), self.nan), pick(inside, time, self.nan)]
        for dest, src in zip(self.history[6:], new, strict=True):
            self.put(dest, src, rewrite)
        self.put(self.start, stop, move)
        self.put(self.left, observed, move)
        self.put(time, end, sample)
        self.put(actual, right, sample)


def emit(cx, command_slots):
    scan = _Scan(cx)
    events = _rows(cx.fields['events'])
    commands = scan.stream(events[:3 * command_slots], True)
    samples = scan.stream(events[3 * command_slots:], False)
    records = _rows(cx.fields['records'])
    resident = len(cx.shapes)
    for offset in range(0, len(records), 13):
        scan.step(commands, samples, records[offset:offset + 13])
        for slot in range(resident, len(cx.shapes)):
            if slot not in cx.free:
                cx.release(_conv.Tile(slot, 0, 1, 0, cx.shapes[slot][-1]))


@dataclass(kw_only=True)
class TrackingKernel(_conv.Kernel):
    command_slots: int

    def run(self, commands, samples, *, band, hold, state=None, reset=False):
        data = bind(self, commands, samples, band=band, hold=hold, state=state, reset=reset)
        return unpack(self.simulate(data))


def build(m, G=1, *, command_slots=4, sample_slots=3):
    """Command capacity includes carried entries; both streams may contain padding."""
    nu = m if isinstance(m, int) else m.nu
    slots = command_slots + sample_slots
    if nu < 1 or min(command_slots, sample_slots) < 0 or not slots:
        raise ValueError('invalid tracking dimensions')
    cx = _conv.Context(G)
    names = dict.fromkeys(BINDING.reads + BINDING.writes)
    for name, rows in zip(names, (5, 3 * slots, 16, 13 * slots, 1), strict=True):
        cx.fields[name] = cx.temp(rows, nu)
    emit(cx, command_slots)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = 6

    @nki.jit
    def kernel(controls, events, history):
        inputs = (controls, events, history)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    return TrackingKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                          kernel, shapes[:3], command_slots=command_slots)


def bind(kernel, commands, samples, *, band, hold, state=None, reset=False):
    """Serialize streams in input order; -2 identifies a per-drive history slot."""
    nenv = samples.value.shape[0]
    nu = kernel.shapes[0][-1]
    slots = kernel.shapes[1][2] // 3
    shape = (nenv, nu)
    reset = np.broadcast_to(reset, (nenv,))
    params = np.asarray([band, hold], np.float32)
    if reset.dtype != bool or params.shape != (2,) or not np.isfinite(params).all() or np.any(params < 0):
        raise ValueError('invalid tracking controls')
    controls = np.empty((nenv, 5, nu), np.float32)
    controls[:, 0] = np.arange(nu)
    controls[:, 1] = reset[:, None]
    controls[:, 2:4] = params[:, None]
    controls[:, 4] = np.nan
    events = np.zeros((nenv, slots, 3, nu), np.float32)
    events[:, :, 0] = -1
    capacity = kernel.command_slots
    offset = capacity - commands.value.shape[1]
    if offset < 0 or samples.value.shape[1] > slots - capacity:
        raise ValueError('event capacity exceeded')
    for first, stream in ((offset, commands), (capacity, samples)):
        ids, times, values = stream
        if ids.shape != times.shape or ids.shape != values.shape or ids.ndim != 2 or ids.shape[0] != nenv:
            raise ValueError('inconsistent event shapes')
        if ids.dtype.kind not in 'iu' or np.any((ids < -1) | (ids >= nu)):
            raise ValueError('invalid drive ID')
        if times.dtype != np.float32 or values.dtype != np.float32 or not np.isfinite(times[ids >= 0]).all():
            raise ValueError('expected float32 events with finite timestamps')
        if stream is commands and not np.isfinite(values[ids >= 0]).all():
            raise ValueError('nonfinite target')
        events[:, first:first + ids.shape[1]] = np.stack(stream, axis=2)[..., None]
    history = np.zeros((nenv, 16, nu), np.float32)
    history[:, [0, 1, 13, 14, 15]] = np.nan
    if state is not None:
        if state.time.dtype != np.float32 or any(field.shape != shape for field in state):
            raise ValueError('incompatible tracking state')
        history[:, :6] = np.stack(state[:6], axis=1)
        for env, drive in np.ndindex(shape):
            current = state.current[env, drive]
            if current is not None:
                history[env, 6:, drive] = (1, *current)
            queue = state.pending[env, drive]
            if len(queue) > offset:
                raise ValueError('command capacity must include pending history')
            for slot, entry in enumerate(queue):
                events[env, slot, :, drive] = (-2, *entry)
    return _Data(nenv, np.float32, controls, events.reshape(nenv, slots * 3, nu), history,
                 np.empty((nenv, slots * 13, nu), np.float32), np.empty((nenv, 1, nu), np.float32))


def unpack(data):
    if data.invalid.any():
        raise ValueError('command behind processed sample or non-increasing samples')
    history = data.history
    shape = (data.nenv, history.shape[-1])
    current, pending, completed = (np.empty(shape, object) for _ in range(3))
    for env, drive in np.ndindex(shape):
        if history[env, 6, drive]:
            current[env, drive] = CommandStats(*history[env, 7:, drive])
        rows = data.records[env, :, drive].reshape(-1, 13)
        pending[env, drive] = tuple(tuple(row[1:3]) for row in rows if row[0])
        completed[env, drive] = tuple(CommandStats(*row[4:]) for row in rows if row[3])
    return TrackingView(TrackingState(*history[:, :6].transpose(1, 0, 2), current, pending), completed)
