"""Batched support clocks and touchdown-to-touchdown history."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('support_phase_view', ('frame', 'masks', 'history', 'flags'), ('next_history', 'next_flags'))
REAL = ('last_time', 'pending_time', 'support_time', 'air_time', 'last_support', 'period', 'duty_factor')
BITS = ('initialized', 'pending', 'contact', 'cycle_valid', 'touchdown', 'liftoff')
SupportPhase = namedtuple('SupportPhase', 'initialized last_time pending pending_time contact support_time '
                          'air_time last_support period duty_factor cycle_valid touchdown liftoff')


def emit(cx):
    fields = cx.fields
    resident = set(range(len(cx.shapes))) - cx.free

    def release_except(*values):
        live = resident | {value.slot for value in values}
        for slot in set(range(len(cx.shapes))) - live - cx.free:
            cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))

    op = cx.binary

    def rows(name):
        tile = fields[name]
        return [tile.rows(index, 1) for index in range(tile.shape[0])]

    load, now, high, low, dwell = rows('frame')
    active, sampled, reset = rows('masks')
    keep = op('lt', reset, 1.)
    old = [op('mul', value, keep) for value in rows('history')]
    last, age, support, air, previous, period, duty = old
    initialized, pending, contact, valid = [op('mul', flag, keep) for flag in rows('flags')[:4]]
    read = op('mul', active, sampled)
    elapsed = op('mul', op('sub', now, last), op('mul', initialized, active))
    started = op('ge', op('add', initialized, read), 1.)
    out_time, out_age, out_support, out_air, out_previous, out_period, out_duty = rows('next_history')
    cx.issue('mul', out_time, started, now)

    rejected = cx.select(contact, op('greater', load, low), op('greater', high, load))
    candidate = cx.select(read, op('lt', rejected, 1.), pending)
    duration = op('mul', op('add', age, elapsed), pending)
    mature = op('lt', op('greater', dwell, duration), 1.)
    switch = op('mul', op('mul', read, candidate), mature)
    waiting = op('sub', candidate, switch)
    cx.issue('mul', out_age, duration, waiting)
    lift = op('mul', switch, contact)
    touch = op('sub', switch, lift)
    grounded = op('add', op('sub', contact, lift), touch)
    out_started, out_waiting, out_grounded, out_valid, out_touch, out_lift = rows('next_flags')
    cx.issue('copy', out_started, started)
    cx.issue('copy', out_waiting, waiting)
    cx.issue('copy', out_grounded, grounded)
    cx.issue('copy', out_touch, touch)
    cx.issue('copy', out_lift, lift)
    release_except(support, air, previous, period, duty, valid, elapsed, contact, grounded, touch, lift)

    stance = op('mul', contact, op('add', support, elapsed))
    flight = op('mul', op('lt', contact, 1.), op('add', air, elapsed))
    cx.issue('mul', out_support, grounded, stance)
    cx.issue('mul', out_air, op('lt', grounded, 1.), flight)
    cx.issue('copy', out_previous, previous)
    cx.issue('copy_if', out_previous, stance, lift)
    zero = op('fill', flight, 0.)
    complete = op('mul', touch, op('greater', out_previous, zero))
    cx.issue('mul', complete, complete, op('greater', flight, zero))
    total = op('add', out_previous, flight)
    release_except(period, duty, valid, complete, total)
    ratio = emit_div(cx, out_previous, cx.select(complete, total, 1.))
    cx.issue('copy', out_period, period)
    cx.issue('copy_if', out_period, total, complete)
    cx.issue('copy', out_duty, duty)
    cx.issue('copy_if', out_duty, ratio, complete)
    settled = op('ge', op('add', valid, complete), 1.)
    cx.issue('copy', out_valid, settled)
    release_except()


def build(ends, G=1):
    """Specialize only the support count and physical batch width."""
    if type(ends) is not int or ends < 1:
        raise ValueError('expected positive support count')
    cx = _conv.Context(G)
    counts = (5, 3, len(REAL), len(BITS), len(REAL), len(BITS))
    for index, name in enumerate(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(counts[index], ends, nl.int32 if index % 2 else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(counts)

    @nki.jit
    def kernel(frame, masks, history, flags):
        args = (frame, masks, history, flags)
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx in range(4):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        _conv.execute_ops(slots, ops)
        outputs = []
        for idx in (4, 5):
            output = nl.ndarray(shapes[idx], types[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[idx])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:4], (np.float32, np.int32) * 2)


class SupportStream:
    """One independent stream per batch. Only swap banks after every launch succeeds."""

    def __init__(self, kernel, nenv):
        self.kernel = kernel
        self.shape = (nenv, kernel.shapes[0][-1])
        self.banks = [(np.zeros((nenv, len(REAL), self.shape[1]), np.float32),
                       np.zeros((nenv, len(BITS), self.shape[1]), np.int32)) for _ in range(2)]
        self.current = 0

    def step(self, normal_load, time, high, low, min_duration=0, *, active=None, sampled=None, reset_ids=()):
        """Advance one timestamped frame; the returned snapshot survives bank reuse."""
        nenv, ends = self.shape
        if normal_load.shape != self.shape or normal_load.dtype != np.float32:
            raise ValueError('expected float32 load matrix matching stream')
        now = np.asarray(time, np.float32)
        if now.shape not in ((), (nenv,), self.shape) or not np.isfinite(now).all():
            raise ValueError('invalid timestamp')
        now = np.broadcast_to(now[:, None] if now.ndim == 1 else now, self.shape)
        limits = [np.asarray(value, np.float32) for value in (high, low, min_duration)]
        if any(value.shape not in ((), (ends,)) or not np.isfinite(value).all() for value in limits):
            raise ValueError('invalid per-end limits')
        if (limits[0] <= limits[1]).any() or (limits[2] < 0).any():
            raise ValueError('expected high > low and nonnegative min_duration')
        active = np.ones(nenv, bool) if active is None else np.asarray(active)
        sampled = np.ones(self.shape, bool) if sampled is None else np.asarray(sampled)
        if active.shape != (nenv,) or sampled.shape != self.shape or active.dtype != bool or sampled.dtype != bool:
            raise ValueError('expected boolean active rows and sampled ends')
        if not np.isfinite(normal_load[active[:, None] & sampled]).all():
            raise ValueError('nonfinite sampled load')
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise ValueError('expected integer reset_ids')
        reset = np.zeros(nenv, bool)
        if ids.size:
            if (ids < 0).any() or (ids >= nenv).any():
                raise IndexError('reset_ids outside batch')
            reset[ids] = True
        history, flags = self.banks[self.current]
        if ((now < history[:, 0]) & (flags[:, 0] != 0) & ~reset[:, None]).any():
            raise ValueError('time moved backwards without reset')
        frame = np.stack([normal_load, now, *(np.broadcast_to(value, self.shape) for value in limits)], axis=1)
        masks = np.stack([np.broadcast_to(active[:, None], self.shape), sampled,
                          np.broadcast_to(reset[:, None], self.shape)], axis=1)
        data = SimpleNamespace(nenv=nenv, frame=frame, masks=masks, history=history, flags=flags)
        target = self.banks[1 - self.current]
        width = 128 * self.kernel.G
        for batch, args in enumerate(self.kernel.batches(data)):
            for dest, result in zip(target, self.kernel.simulate_batch(*args), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, *dest.shape[1:])[:len(chunk)]
        self.current = 1 - self.current
        values = {name: target[0][:, index].copy() for index, name in enumerate(REAL)}
        values.update({name: target[1][:, index].astype(bool) for index, name in enumerate(BITS)})
        return SupportPhase(**values)
