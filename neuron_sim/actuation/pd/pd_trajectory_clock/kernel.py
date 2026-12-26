"""Fused playback clock, Hermite sampling and coupled implicit drive step."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'pd_trajectory_clock',
    ('inertia', 'qpos', 'qvel', 'key_time', 'key_qpos', 'key_qvel', 'kp', 'kd', 'timestep',
     'time', 'target_time', 'rate', 'paused', 'pause', 'reset', 'speed', 'slew', 'force_min', 'force_max',
     'enabled', 'qfrc_applied'),
    ('next_time', 'next_target_time', 'next_rate', 'next_paused', 'target_qpos', 'target_qvel',
     'unlimited_force', 'actuator_force', 'qacc', 'next_qvel', 'next_qpos', 'failed'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MASKS = {'paused', 'pause', 'reset', 'enabled', 'next_paused', 'failed'}


@dataclass(frozen=True)
class ClockSpec:
    nv: int
    nkey: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


class ClockState(NamedTuple):
    time: np.ndarray
    target_time: np.ndarray
    rate: np.ndarray
    paused: np.ndarray


class StepResult(NamedTuple):
    state: ClockState
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    qpos: np.ndarray


def bind(inertia, qpos, qvel, key_time, key_qpos, key_qvel, kp, kd, timestep, *,
         state=None, pause=False, reset=False, speed=1, slew=1, force_min=-np.inf,
         force_max=np.inf, enabled=True, qfrc_applied=0):
    """Return a static shape spec and fresh runtime data, without sampling the path."""
    inertia = np.asarray(inertia)
    if inertia.ndim != 3 or inertia.dtype != np.float32 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected symmetric float32 inertia batch')
    count, nv = inertia.shape[:2]
    key_time, key_qpos, key_qvel = (np.asarray(value, np.float32) for value in (key_time, key_qpos, key_qvel))
    if (key_time.ndim != 1 or key_time.size < 2 or not np.isfinite(key_time).all()
            or (key_time[1:] <= key_time[:-1]).any() or key_qpos.shape != (key_time.size, nv)
            or key_qvel.shape != key_qpos.shape):
        raise ValueError('expected increasing key times and matching key vectors')
    if state is None:
        state = ClockState(0, key_time[0], 0, False)
    clocks = tuple(np.broadcast_to(np.asarray(value, np.float32), (count,))
                   for value in (timestep, state.time, state.target_time, state.rate, speed, slew))
    dt, time, cursor, rate, speed, slew = clocks
    if (not all(np.isfinite(value).all() for value in clocks)
            or (dt <= 0).any() or (rate < 0).any() or (speed < 0).any() or (slew <= 0).any()):
        raise ValueError('invalid clock or speed')
    paused, pause, reset = (np.broadcast_to(np.asarray(value, bool), (count,))
                            for value in (state.paused, pause, reset))
    shape = (count, nv)
    qpos, qvel, kp, kd, low, high, load = (np.broadcast_to(np.asarray(value, np.float32), shape)
                                         for value in (qpos, qvel, kp, kd, force_min, force_max, qfrc_applied))
    if (kp < 0).any() or (kd < 0).any() or (low > high).any():
        raise ValueError('invalid gains or limits')
    keys = (np.broadcast_to(value, (count, *value.shape)) for value in (key_time, key_qpos, key_qvel))
    outputs = (np.empty_like(time) for _ in range(3))
    vectors = (np.empty_like(qpos) for _ in range(7))
    data = _Data(count, np.float32, inertia, qpos, qvel, *keys, kp, kd, dt, time, cursor, rate, paused, pause, reset,
                 speed, slew, low, high, np.broadcast_to(np.asarray(enabled, bool), shape), load,
                 *outputs, np.empty_like(paused), *vectors, np.empty_like(paused))
    return ClockSpec(nv, key_time.size), data


def _clock(cx, spec):
    fields = cx.fields
    dt, speed, slew = (fields[name] for name in ('timestep', 'speed', 'slew'))
    time, cursor, rate, paused = (fields[name] for name in BINDING.writes[:4])
    first = fields['key_time'].rows(0, 1)
    last = fields['key_time'].rows(spec.nkey - 1, 1)
    zero = cx.binary('fill', dt, 0.)
    start = cx.select(fields['paused'], zero, fields['rate'])
    change = cx.binary('sub', speed, start)
    gap = cx.binary('abs', change)
    limit = cx.binary('mul', slew, dt)
    rising = cx.binary('ge', change, 0.)
    cx.release(change)
    signed = cx.binary('neg', limit)
    cx.issue('copy_if', signed, limit, rising)
    cx.release(rising)
    cx.issue('add', signed, start, signed)
    partial = cx.binary('greater', gap, limit)
    cx.release(limit)
    cx.issue('copy', rate, speed)
    cx.issue('copy_if', rate, signed, partial)
    cx.release(signed)
    cx.release(partial)
    ramp = emit_recip(cx, slew)
    cx.issue('mul', ramp, gap, ramp)
    cx.release(gap)
    longer = cx.binary('greater', ramp, dt)
    cx.issue('copy_if', ramp, dt, longer)
    cx.release(longer)
    cx.issue('add', start, start, rate)
    cx.issue('mul', start, start, ramp)
    cx.issue('scale', start, start, .5)
    cx.issue('sub', ramp, dt, ramp)
    cx.issue('mul', ramp, rate, ramp)
    cx.issue('add', cursor, start, ramp)
    cx.release(start)
    cx.release(ramp)
    cx.issue('copy_if', cursor, zero, fields['pause'])
    cx.issue('add', cursor, fields['target_time'], cursor)
    finished = cx.binary('greater', last, cursor)
    cx.issue('le', finished, finished, 0.)
    cx.issue('copy_if', cursor, last, finished)
    cx.issue('copy_if', cursor, first, fields['reset'])
    for mask in (finished, fields['pause'], fields['reset']):
        cx.issue('copy_if', rate, zero, mask)
    cx.release(finished)
    cx.issue('add', time, fields['time'], dt)
    cx.issue('copy_if', time, zero, fields['reset'])
    cx.release(zero)
    clear = cx.temp(1, 1, nl.int32)
    cx.issue('fill', clear, clear, 0.)
    cx.issue('copy', paused, fields['pause'])
    cx.issue('copy_if', paused, clear, fields['reset'])
    cx.release(clear)


def _sample(cx, spec):
    fields = cx.fields
    times, positions, velocities = (fields[name] for name in ('key_time', 'key_qpos', 'key_qvel'))
    cursor = fields['next_target_time']
    size = spec.nv
    ones = cx.temp(2 * size, 1)
    cx.issue('fill', ones, ones, 1.)
    left, right = (cx.binary('copy', times.rows(index, 1)) for index in (spec.nkey - 2, spec.nkey - 1))
    pair = cx.binary('copy', positions.rows((spec.nkey - 2) * size, 2 * size))
    tangents = cx.binary('copy', velocities.rows((spec.nkey - 2) * size, 2 * size))
    for index in reversed(range(spec.nkey - 2)):
        before = cx.binary('greater', times.rows(index + 1, 1), cursor)
        cx.issue('copy_if', left, times.rows(index, 1), before)
        cx.issue('copy_if', right, times.rows(index + 1, 1), before)
        mask = cx.binary('mul_rows', ones, before)
        for dst, src in ((pair, positions), (tangents, velocities)):
            cx.issue('copy_if', dst, src.rows(index * size, 2 * size), mask)
        cx.release(mask)
        cx.release(before)
    duration = cx.binary('sub', right, left)
    cx.release(right)
    elapsed = cx.binary('sub', cursor, left)
    cx.release(left)
    inverse = emit_recip(cx, duration)
    cx.issue('mul', duration, duration, duration)
    inverse_square = emit_recip(cx, duration)
    cx.release(duration)
    pos, end = pair.rows(0, size), pair.rows(size, size)
    vel, terminal = tangents.rows(0, size), tangents.rows(size, size)
    slope = cx.binary('sub', end, pos)
    cx.issue('mul_rows', slope, slope, inverse)
    quadratic = cx.binary('scale', slope, 3.)
    twice = cx.binary('scale', vel, 2.)
    cx.issue('sub', quadratic, quadratic, twice)
    cx.release(twice)
    cx.issue('sub', quadratic, quadratic, terminal)
    cx.issue('mul_rows', quadratic, quadratic, inverse)
    cx.release(inverse)
    cubic = cx.binary('add', vel, terminal)
    cx.issue('scale', slope, slope, 2.)
    cx.issue('sub', cubic, cubic, slope)
    cx.release(slope)
    cx.issue('mul_rows', cubic, cubic, inverse_square)
    cx.release(inverse_square)
    target, tangent = fields['target_qpos'], fields['target_qvel']
    cx.issue('mul_rows', target, cubic, elapsed)
    for coefficient in (quadratic, vel):
        cx.issue('add', target, coefficient, target)
        cx.issue('mul_rows', target, target, elapsed)
    cx.issue('add', target, pos, target)
    triple = cx.binary('scale', elapsed, 3.)
    cx.issue('mul_rows', tangent, cubic, triple)
    cx.release(triple)
    cx.release(cubic)
    cx.issue('scale', quadratic, quadratic, 2.)
    cx.issue('add', tangent, quadratic, tangent)
    cx.release(quadratic)
    cx.issue('mul_rows', tangent, tangent, elapsed)
    cx.release(elapsed)
    cx.issue('add', tangent, vel, tangent)
    cx.release(pair)
    cx.release(tangents)
    cx.issue('mul_rows', tangent, tangent, fields['next_rate'])
    zero = cx.binary('fill', tangent, 0.)
    for index in (0, spec.nkey - 1):
        outside = cx.binary('greater', times.rows(index, 1), cursor)
        if index:
            cx.issue('le', outside, outside, 0.)
        mask = cx.binary('mul_rows', ones.rows(0, size), outside)
        cx.issue('copy_if', target, positions.rows(index * size, size), mask)
        cx.issue('copy_if', tangent, zero, mask)
        cx.release(mask)
        cx.release(outside)
    cx.release(zero)
    cx.release(ones)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for index in range(matrix.shape[0]):
            pivot = matrix.rows(index, 1).cols(index)
            cx.issue('add', pivot, pivot, diagonal.rows(index, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    cx.issue('copy_if', cx.fields['failed'], failed, failed)
    cx.release(failed)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(matrix)
    cx.release(inverse)


def emit(cx, model, constants):
    _clock(cx, model)
    _sample(cx, model)
    fields = cx.fields
    dt, pos, vel, enabled = (fields[name] for name in ('timestep', 'qpos', 'qvel', 'enabled'))
    raw, force, acc, next_vel, next_pos = (fields[name] for name in BINDING.writes[6:11])
    kp, kd = (cx.select(enabled, fields[name], 0.) for name in ('kp', 'kd'))
    cx.issue('sub', raw, fields['target_qpos'], pos)
    cx.issue('mul_rows', force, vel, dt)
    cx.issue('sub', raw, raw, force)
    cx.issue('mul', raw, kp, raw)
    cx.issue('sub', force, fields['target_qvel'], vel)
    cx.issue('mul', force, kd, force)
    cx.issue('add', raw, raw, force)
    diagonal = cx.binary('mul_rows', kp, dt)
    cx.release(kp)
    cx.issue('add', diagonal, kd, diagonal)
    cx.release(kd)
    cx.issue('mul_rows', diagonal, diagonal, dt)
    cx.issue('fill', fields['failed'], fields['failed'], 0.)
    cx.issue('add', acc, raw, fields['qfrc_applied'])
    _solve(cx, acc, diagonal)
    cx.issue('mul', diagonal, diagonal, acc)
    cx.issue('sub', raw, raw, diagonal)
    cx.release(diagonal)
    low, high = fields['force_min'], fields['force_max']
    below = cx.binary('greater', low, raw)
    clipped = cx.select(below, low, raw)
    cx.release(below)
    above = cx.binary('greater', clipped, high)
    cx.issue('copy_if', clipped, high, above)
    cx.release(above)
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, clipped, enabled)
    cx.release(clipped)
    cx.issue('add', acc, force, fields['qfrc_applied'])
    _solve(cx, acc)
    cx.issue('mul_rows', next_vel, acc, dt)
    cx.issue('add', next_vel, vel, next_vel)
    cx.issue('mul_rows', next_pos, next_vel, dt)
    cx.issue('add', next_pos, pos, next_pos)


def build(m=None, G=1, *, nv=None, nkey=None):
    if m is None:
        m = ClockSpec(nv, nkey)
    if type(m.nv) is not int or type(m.nkey) is not int or m.nv < 1 or m.nkey < 2:
        raise ValueError('expected positive nv and at least two keys')
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(spec, group):
    cx = _conv.Context(group)
    keys, size = spec.nkey, spec.nv
    shapes = {'inertia': (size, size), 'key_time': (keys, 1),
              'key_qpos': (keys * size, 1), 'key_qvel': (keys * size, 1)}
    for name in (*BINDING.reads[8:17], *BINDING.writes[:4], 'failed'):
        shapes[name] = (1, 1)
    for name in BINDING.reads + BINDING.writes:
        dtype = nl.int32 if name in _MASKS and name != 'failed' else nl.float32
        cx.fields[name] = cx.temp(*shapes.get(name, (size, 1)), dtype=dtype)
    emit(cx, spec, ())
    slots_meta, ops = tuple(zip(cx.shapes, cx.dtypes, strict=True)), tuple(cx.ops)
    outputs = tuple((cx.fields[name].slot, nl.int32 if name in _MASKS else nl.float32) for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, key_time, key_qpos, key_qvel, kp, kd, timestep, time, target_time, rate,
               paused, pause, reset, speed, slew, force_min, force_max, enabled, qfrc_applied):
        inputs = (inertia, qpos, qvel, key_time, key_qpos, key_qvel, kp, kd, timestep, time, target_time, rate,
                  paused, pause, reset, speed, slew, force_min, force_max, enabled, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf) for shape, dtype in slots_meta]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        results = []
        for index, dtype in outputs:
            out = nl.ndarray(slots_meta[index][0], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, tuple(cx.shapes[:len(types)]), types)


def unpack(data):
    if data.failed.any():
        raise ValueError('expected positive definite inertia')
    state = ClockState(data.next_time, data.next_target_time, data.next_rate, data.next_paused)
    return StepResult(state, *(getattr(data, name) for name in BINDING.writes[4:-1]))


def step(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    return unpack(build(spec).simulate(data))
