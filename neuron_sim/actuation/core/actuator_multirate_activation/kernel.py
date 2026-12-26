"""Batched integer-clock sample and hold, with resident drive response and history."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp, emit_sincos
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('actuator_multirate_activation', ('ctrl', 'clock', 'response'), ('timeline', 'values'))
_Frame = make_data_class(BINDING.reads)
State = namedtuple('State', 'time next_sample cursor held_ctrl act act_dot')
History = namedtuple('History', 'start end ctrl act act_dot actuator_force')
Result = namedtuple('Result', 'state actuator_force sample_count history')


@dataclass(frozen=True)
class Spec:
    capacity: int
    nu: int
    second: bool
    kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self.kernels:
            self.kernels[key] = factory()
        return self.kernels[key]


def _ticks(value, shape):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iu' or (raw < 0).any() or (raw > np.iinfo(np.int32).max).any():
        raise ValueError('expected nonnegative int32 ticks')
    return np.broadcast_to(raw.astype(np.int32), shape)


def bind(ctrl, period, phase, step_ticks, tick_seconds, ctrlrange, actrange, gain, bias, *,
         tau_rise=None, tau_release=None, omega=None, damping=None, state=None, reset_ids=()):
    """Pack the standalone step ABI. No event times or interval coefficients are derived here."""
    ctrl = np.asarray(ctrl)
    if ctrl.ndim != 3 or ctrl.dtype != np.float32 or not ctrl.shape[2]:
        raise ValueError('expected float32 (nenv, ncommand, nu) ctrl with nonempty drives')
    nenv, capacity, nu = ctrl.shape
    shape = (nenv, nu)
    period, phase = _ticks(period, shape), _ticks(phase, shape)
    ticks = _ticks(step_ticks, (nenv,))
    seconds = np.asarray(tick_seconds, np.float32)
    if (period <= phase).any() or (ticks == 0).any() or seconds.ndim or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('expected phase < period and positive step duration')
    second = omega is not None or damping is not None
    pair = (omega, damping) if second else (tau_rise, tau_release)
    if any(value is None for value in pair) or (second and (tau_rise is not None or tau_release is not None)):
        raise ValueError('supply exactly one complete response pair')
    params = [np.asarray(value, np.float32) for value in (*pair, gain, bias)]
    if any(value.shape != (nu,) or not np.isfinite(value).all() for value in params):
        raise ValueError('expected finite drive parameters')
    if (params[0] < 0).any() or (params[1] < 0).any() or (second and (params[0] == 0).any()):
        raise ValueError('invalid drive rates')
    for bounds in (ctrlrange, actrange):
        bounds = np.asarray(bounds, np.float32)
        if bounds.shape != (nu, 2) or not np.isfinite(bounds).all() or (bounds[:, 0] > bounds[:, 1]).any():
            raise ValueError('expected finite ordered drive bounds')
        params.extend(bounds.T)
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or (ids < 0).any() or (ids >= nenv).any():
        raise ValueError('invalid reset_ids')
    reset = np.full(nenv, state is None, np.int32)
    reset[ids.astype(np.int64)] = 1
    if state is None:
        state = State(np.zeros(nenv, np.int64), *(np.zeros(shape, np.int64) for _ in range(2)),
                      *(np.zeros(shape, np.float32) for _ in range(3)))
    if any(value.shape != ((nenv,) if index == 0 else shape) or value.dtype != (np.int64 if index < 3 else np.float32)
           for index, value in enumerate(state)):
        raise ValueError('state shape or precision mismatch')
    now, event, cursor = (_ticks(value, value.shape) for value in state[:3])
    if ((event < now[:, None]) & (reset[:, None] == 0)).any():
        raise ValueError('expired clock')
    clocks = (period, phase, ticks[:, None], reset[:, None], now[:, None], event, cursor)
    clock = np.stack([np.broadcast_to(value, shape) for value in clocks], 1)
    real = (*state[3:], *params, seconds, np.arange(nu, dtype=np.float32))
    response = np.stack([np.broadcast_to(value, shape) for value in real], 1)
    bank = ctrl if capacity else np.zeros((nenv, 1, nu), np.float32)
    return Spec(capacity, nu, second), _Frame(nenv, np.float32, bank, clock, response)


def step(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    return _conv.run_segment(model, data, BINDING.segment)[0]


@dataclass(kw_only=True)
class ActivationKernel(_conv.Kernel):
    spec: Spec

    def execute(self, data, launch):
        if data.dtype != np.float32:
            raise TypeError('expected float32 inputs')
        slots, nu = self.spec.capacity + 1, self.spec.nu
        timeline = np.empty((data.nenv, 4 + 2 * slots, nu), np.int64)
        values = np.empty((data.nenv, 4 + 4 * slots, nu), np.float32)
        batch = 128 * self.G
        for index, args in enumerate(self.batches(data)):
            for target, output in zip((timeline, values), launch(*args), strict=True):
                part = target[index * batch:(index + 1) * batch]
                part[:] = output.reshape(batch, *target.shape[1:])[:len(part)]
        time, event, cursor, count = timeline[:, :4].transpose(1, 0, 2)
        if ((count > 0) & (cursor > self.spec.capacity)).any():
            raise ValueError('missing due command')
        if (time <= 0).any() or (event < time).any() or (cursor < 0).any():
            raise ValueError('sample clock overflow')
        held, act, speed, force = values[:, :4].transpose(1, 0, 2)
        start, end = np.split(timeline[:, 4:], 2, axis=1)
        width = slots
        while width and (start[:, width - 1] == -1).all():
            width -= 1
        history = History(*(value[:, :width] for value in (start, end, *np.split(values[:, 4:], 4, axis=1))))
        return Result(State(time[:, 0], event, cursor, held, act, speed), force, count, history)

    def simulate(self, data):
        return self.execute(data, self.simulate_batch)


def _execute(slots, ops):
    for kind, dest, left, right in ops:
        if kind in ('iadd', 'isub'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.add if kind == 'iadd' else nl.subtract,
                               engine=nisa.engine.gpsimd)
        elif kind == 'expand':
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy(dst=dst, src=source, engine=nisa.vector_engine)
        elif kind == 'gather':
            for lane in range(slots[dest[0]].shape[1]):
                nisa.nc_n_gather(dst=slots[dest[0]][:, lane, :, :], data=slots[left[0]][:, lane, :, :],
                                 indices=slots[right[0]][:, lane, :, :])
        else:
            _conv.execute_ops(slots, ((kind, dest, left, right),))


def _extra(cx, kind, dst, left, right=None):
    cx.ops.append((kind, dst.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector' if kind == 'expand' else 'GpSimd'] += cx.G if kind == 'gather' else 1
    return dst


def _clip(cx, value, lower, upper):
    low = cx.select(cx.binary('greater', lower, value), lower, value)
    return cx.select(cx.binary('greater', low, upper), upper, low)


def _decay(cx, arg, *, fraction=False):
    """exp(-arg) or its complement, evaluating short intervals without cancellation."""
    op = cx.binary
    keep = _live(cx)
    small = op('lt', arg, 2.)
    reduced = op('scale', cx.select(small, arg, 0.), 0.125)
    poly = op('fill', arg, 1 / 5040)
    for coefficient in (-1 / 720, 1 / 120, -1 / 24, 1 / 6, -0.5, 1.):
        cx.issue('mul', poly, poly, reduced)
        cx.issue('offset', poly, poly, coefficient)
    cx.issue('mul', poly, poly, reduced)
    for _ in range(3):
        cx.issue('mul', poly, poly, op('offset', op('neg', poly), 2.))
    regular = emit_exp(cx, op('neg', arg))
    complement = regular if fraction else poly
    cx.issue('neg', complement, complement)
    cx.issue('offset', complement, complement, 1.)
    result = cx.select(small, poly, regular)
    _release_except(cx, keep | {result.slot})
    return result


def _transition(cx, dt, rate, decay, second):
    op = cx.binary
    if not second:
        fractions = []
        for tau in (rate, decay):
            positive = op('greater', tau, op('fill', tau, 0.))
            arg = emit_div(cx, dt, cx.select(positive, tau, 1.))
            fractions.append(cx.select(positive, _decay(cx, arg, fraction=True), 1.))
        return fractions
    under, over = op('lt', decay, 1.), op('greater', decay, op('fill', decay, 1.))
    delta = op('abs', op('offset', op('mul', decay), -1.))
    safe = cx.select(op('add', under, over), delta, 1.)
    root = op('mul', safe, emit_rsqrt(cx, safe))
    freq = op('mul', rate, root)
    drag = op('mul', decay, rate)
    envelope = _decay(cx, op('mul', drag, dt))
    sine, cosine = emit_sincos(cx, op('mul', freq, dt))
    cosine = cx.select(under, op('mul', envelope, cosine), envelope)
    sine = cx.select(under, emit_div(cx, op('mul', envelope, sine), freq), op('mul', dt, envelope))
    slow = _decay(cx, emit_div(cx, op('mul', rate, dt), op('add', decay, root)))
    gap = op('scale', freq, 2.)
    diff = op('mul', slow, _decay(cx, op('mul', gap, dt), fraction=True))
    cosine = cx.select(over, op('sub', slow, op('scale', diff, 0.5)), cosine)
    sine = cx.select(over, emit_div(cx, diff, gap), sine)
    product = op('mul', drag, sine)
    return (op('add', cosine, product), sine, op('neg', op('mul', op('mul', rate), sine)), op('sub', cosine, product))


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_except(cx, keep):
    for index in _live(cx) - keep:
        cx.release(_conv.Tile(index, 0, cx.shapes[index][2], 0, cx.shapes[index][3]))


def emit(cx, model):
    """Scan clocks, evaluate all interval transitions together, then commit in order."""
    op = cx.binary
    bank, clock, response, timeline, values = (cx.fields[name] for name in (*BINDING.reads, *BINDING.writes))
    slots, nu = model.capacity + 1, model.nu
    resident = _live(cx)
    period, phase, ticks, reset, now, previous, index = (clock.rows(row, 1) for row in range(7))
    old, initial, velocity, rate, decay, gain, bias, low, high, lower, upper, seconds, drive = (
        response.rows(row, 1) for row in range(13))
    stop, event, cursor, count = (timeline.rows(row, 1) for row in range(4))
    held, act, speed, force = (values.rows(row, 1) for row in range(4))
    zero = op('fill', old, 0.)
    izero = cx.temp(1, nu, nl.int32)
    cx.issue('fill', izero, izero, 0)
    start = cx.temp(1, nu, nl.int32)
    for dst, src, restart in ((start, now, izero), (event, previous, phase), (cursor, index, izero),
                              (held, old, _clip(cx, zero, low, high)), (act, initial, _clip(cx, zero, lower, upper)),
                              (speed, velocity, zero)):
        cx.issue('copy', dst, src)
        cx.issue('copy_if', dst, restart, reset)
    _extra(cx, 'iadd', stop, start, ticks)
    cx.issue('fill', count, count, 0)
    cx.issue('fill', force, force, 0.)
    addresses = cx.temp(slots, nu, nl.uint32)
    durations, due, active = (cx.temp(slots, nu) for _ in range(3))
    scan_live = _live(cx)
    for slot in range(slots):
        remaining = _extra(cx, 'isub', cx.temp(1, nu, nl.int32), stop, start)
        wait = _extra(cx, 'isub', cx.temp(1, nu, nl.int32), event, start)
        valid = active.rows(slot, 1)
        cx.issue('ge', valid, remaining, 1)
        take = due.rows(slot, 1)
        cx.issue('mul', take, valid, op('le', wait, 0))
        offset = op('scale', cursor, float(nu))
        address = op('add', offset, drive)
        safe = cx.select(op('lt', address, float(model.capacity * nu)), address, 0.)
        cx.issue('copy', addresses.rows(slot, 1), safe)
        advanced = _extra(cx, 'iadd', cx.temp(1, nu, nl.int32), event, period)
        cx.issue('copy_if', event, advanced, take)
        increment = cx.temp(1, nu, nl.int32)
        cx.issue('copy', increment, take)
        for target in (cursor, count):
            updated = _extra(cx, 'iadd', cx.temp(1, nu, nl.int32), target, increment)
            cx.issue('copy', target, updated)
        end = cx.temp(1, nu, nl.int32)
        cx.issue('copy', end, stop)
        gap = _extra(cx, 'isub', cx.temp(1, nu, nl.int32), event, stop)
        cx.issue('copy_if', end, event, op('lt', gap, 0))
        length = _extra(cx, 'isub', cx.temp(1, nu, nl.int32), end, start)
        cx.issue('mul', durations.rows(slot, 1), op('copy', length), seconds)
        for row, stamp in ((4 + slot, start), (4 + slots + slot, end)):
            dest = timeline.rows(row, 1)
            cx.issue('fill', dest, dest, -1)
            cx.issue('copy_if', dest, stamp, valid)
        cx.issue('copy', start, end)
        _release_except(cx, scan_live)

    commands = _extra(cx, 'gather', cx.temp(slots, nu), bank, addresses)
    expanded = [_extra(cx, 'expand', cx.temp(slots, nu), param) for param in (rate, decay)]
    coefficients = _transition(cx, durations, *expanded, model.second)
    recurrence = resident | {tile.slot for tile in (commands, active, due, zero, *coefficients)}
    _release_except(cx, recurrence)
    for slot in range(slots):
        valid = active.rows(slot, 1)
        target = _clip(cx, commands.rows(slot, 1), low, high)
        cx.issue('copy_if', held, target, due.rows(slot, 1))
        terms = [tile.rows(slot, 1) for tile in coefficients]
        if model.second:
            offset = op('sub', act, held)
            position = op('add', op('add', held, op('mul', terms[0], offset)), op('mul', terms[1], speed))
            updated = op('add', op('mul', terms[2], offset), op('mul', terms[3], speed))
            keep_speed = cx.select(op('greater', updated, zero), op('greater', upper, position),
                                   op('greater', position, lower))
            cx.issue('copy_if', speed, cx.select(keep_speed, updated, 0.), valid)
        else:
            rise = op('greater', held, act)
            fraction = cx.select(rise, *terms)
            position = op('add', act, op('mul', fraction, op('sub', held, act)))
            instant = op('le', cx.select(rise, rate, decay), 0.)
            cx.issue('copy_if', position, held, instant)
        cx.issue('copy_if', act, _clip(cx, position, lower, upper), valid)
        cx.issue('copy_if', force, op('add', op('mul', gain, act), bias), valid)
        for field_index, source in enumerate((held, act, speed, force)):
            dest = values.rows(4 + field_index * slots + slot, 1)
            cx.issue('fill', dest, dest, 0.)
            cx.issue('copy_if', dest, source, valid)
        _release_except(cx, recurrence)
    _release_except(cx, resident)


def _build(model, group):
    cx = _conv.Context(group)
    slots = model.capacity + 1
    rows = (max(1, model.capacity), 7, 13, 4 + 2 * slots, 4 + 4 * slots)
    for index, name in enumerate((*BINDING.reads, *BINDING.writes)):
        cx.fields[name] = cx.temp(rows[index], model.nu, nl.int32 if index in (1, 3) else nl.float32)
    emit(cx, model)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 5

    @nki.jit
    def kernel(ctrl, clock, response):
        tiles = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for index, source in enumerate((ctrl, clock, response)):
            nisa.dma_copy(dst=tiles[index], src=source)
        _execute(tiles, ops)
        results = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in (3, 4))
        for index, output in enumerate(results):
            nisa.dma_copy(dst=output, src=tiles[index + 3])
        return results

    return ActivationKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:3], (np.float32, np.int32, np.float32), spec=model)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
