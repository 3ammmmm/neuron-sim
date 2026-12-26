"""Multi-rate implicit PD. Runtime clocks use nonnegative signed 32-bit ticks."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

_STATE = ('time', 'next_sample', 'target_time', 'target_length', 'target_velocity',
          'feedback_time', 'feedback_length', 'feedback_velocity', 'qvel')
_INPUT = ('inertia', 'actuator_moment', 'qfrc_applied', 'kp', 'kd', 'force_min', 'force_max', 'enabled',
          'period', 'phase', 'delay', 'substep_ticks', 'tick_seconds', 'reset',
          'targets_time', 'targets_length', 'targets_velocity', 'history_time', 'history_length', 'history_velocity')
_OUTPUT = ('sample_count', 'unlimited_force', 'actuator_force', 'qfrc_actuator', 'failed')
BINDING = Binding('implicit_pd_sample_hold', _INPUT + _STATE, _STATE + _OUTPUT)
_Data = make_data_class(BINDING.reads + _OUTPUT)
_INT = ('enabled', 'period', 'phase', 'delay', 'substep_ticks', 'reset', 'targets_time', 'history_time',
        'time', 'next_sample', 'target_time', 'feedback_time', 'sample_count', 'failed')


class Samples(NamedTuple):
    time: np.ndarray
    length: np.ndarray
    velocity: np.ndarray


class State(NamedTuple):
    time: np.ndarray
    next_sample: np.ndarray
    target: Samples
    feedback: Samples


class Result(NamedTuple):
    state: State
    sample_count: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray


def _integer(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['GpSimd'] += 1


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op in ('iadd', 'isub', 'imul', 'igt'):
            func = nl.add if op == 'iadd' else nl.subtract
            if op in ('imul', 'igt'):
                func = nl.multiply if op == 'imul' else nl.greater
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.gpsimd_engine)
        elif op == 'expand':
            out = _conv._view(slots, dst)
            src = _conv._view(slots, left).broadcast(2, out.shape[2])
            nisa.tensor_copy(dst=out, src=src, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _expand(cx, dst, src):
    cx.ops.append(('expand', dst.ref(), src.ref(), None))
    cx.instructions['Vector'] += 1


def _clock(cx, reset):
    """Round a quotient, refine with an integer residual, then correct to floor."""
    fields = cx.fields
    now, cursor, period, count = (fields[key] for key in ('time', 'next_sample', 'period', 'sample_count'))
    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('copy_if', now, zero, fields['reset'])
    cx.release(zero)
    cx.issue('copy_if', cursor, fields['phase'], reset)
    elapsed, residual, product, adjust, event = (cx.temp(*period.shape, nl.int32) for _ in range(5))
    _expand(cx, elapsed, now)
    _integer(cx, 'isub', elapsed, elapsed, cursor)
    _integer(cx, 'iadd', now, now, fields['substep_ticks'])
    due = cx.binary('ge', elapsed, 0)
    cx.issue('fill', residual, residual, 0)
    cx.issue('copy_if', residual, elapsed, due)
    divisor = cx.binary('copy', period)
    inverse = emit_recip(cx, divisor)
    cx.release(divisor)
    quotient = cx.temp(*period.shape)
    cx.issue('fill', count, count, 0)
    for _ in range(2):
        cx.issue('copy', quotient, residual)
        cx.issue('mul', quotient, quotient, inverse)
        cx.issue('copy', adjust, quotient)
        _integer(cx, 'iadd', count, count, adjust)
        _integer(cx, 'imul', product, adjust, period)
        _integer(cx, 'isub', residual, residual, product)
    cx.issue('lt', adjust, residual, 0)
    _integer(cx, 'isub', count, count, adjust)
    cx.issue('copy', adjust, due)
    _integer(cx, 'iadd', count, count, adjust)
    _integer(cx, 'imul', product, count, period)
    _integer(cx, 'iadd', cursor, cursor, product)
    _integer(cx, 'isub', event, cursor, period)
    for tile in (elapsed, residual, product, adjust, quotient, inverse):
        cx.release(tile)
    return event, due


def _hold(cx, stream, cache, cutoff, due, reset):
    times, lengths, velocities = (cx.fields[stream + suffix] for suffix in ('_time', '_length', '_velocity'))
    stamp, length, velocity = (cx.fields[cache + suffix] for suffix in ('_time', '_length', '_velocity'))
    candidate, newer, future = (cx.temp(*stamp.shape, nl.int32) for _ in range(3))
    mask = cx.binary('fill', length, 0.)
    cx.issue('fill', candidate, candidate, -1)
    cx.issue('copy_if', stamp, candidate, reset)
    for field in (length, velocity):
        cx.issue('copy_if', field, mask, reset)
    for index in range(times.shape[0]):
        _expand(cx, candidate, times.rows(index, 1))
        _integer(cx, 'igt', newer, candidate, stamp)
        _integer(cx, 'igt', future, candidate, cutoff)
        cx.issue('greater', mask, newer, future)
        cx.issue('mul', mask, mask, due)
        for dst, src in ((stamp, candidate), (length, lengths.cols(index)), (velocity, velocities.cols(index))):
            cx.issue('copy_if', dst, src, mask)
    for tile in (candidate, newer, future, mask):
        cx.release(tile)
    return cx.binary('ge', stamp, 0)


def _matvec(cx, matrix, vector, transpose=False):
    rows, cols = matrix.shape
    stride = cx.shapes[matrix.slot][-1]
    if transpose:
        rows, cols = cols, rows
    product = cx.temp(rows, cols)
    result = cx.temp(rows, 1)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, product, rows, cols, cols, 1),
                  _chol._pattern(cx, matrix, rows, cols, 1 if transpose else stride, stride if transpose else 1),
                  _chol._pattern(cx, vector, rows, cols, 0, cx.shapes[vector.slot][-1]))
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _solve(cx, matrix, force, duration):
    load = cx.binary('add', force, cx.fields['qfrc_applied'])
    cx.issue('mul_rows', load, load, duration)
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, load)
    cx.issue('add', cx.fields['failed'], cx.fields['failed'], failed)
    for tile in (matrix, inverse, failed):
        cx.release(tile)
    return load


def _response(cx, active):
    fields = cx.fields
    moment, mass = fields['actuator_moment'], fields['inertia']
    nu, nv = moment.shape
    duration = cx.binary('copy', fields['substep_ticks'])
    cx.issue('mul', duration, duration, fields['tick_seconds'])
    kp, kd = (cx.select(active, fields[key], 0.) for key in ('kp', 'kd'))
    damping = cx.binary('mul_rows', kp, duration)
    cx.issue('add', damping, damping, kd)
    raw = fields['unlimited_force']
    speed = fields['feedback_velocity']
    change = cx.binary('mul_rows', speed, duration)
    cx.issue('sub', raw, fields['target_length'], fields['feedback_length'])
    cx.issue('sub', raw, raw, change)
    cx.issue('mul', raw, raw, kp)
    cx.issue('sub', change, fields['target_velocity'], speed)
    cx.issue('mul', change, change, kd)
    cx.issue('add', raw, raw, change)
    for tile in (kp, kd, change):
        cx.release(tile)

    effective = cx.binary('copy', mass)
    weight = cx.binary('mul_rows', damping, duration)
    outer = cx.temp(nv, nv)
    scaled = cx.temp(1, nv)
    for drive in range(nu):
        row = moment.rows(drive, 1)
        _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, scaled, 1, nv, 0, 1),
                      _chol._pattern(cx, weight.rows(drive, 1), 1, nv, 0, 0), _chol._pattern(cx, row, 1, nv, 0, 1))
        _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, outer, nv, nv, nv, 1),
                      _chol._pattern(cx, row, nv, nv, 1, 0), _chol._pattern(cx, scaled, nv, nv, 0, 1))
        cx.issue('add', effective, effective, outer)
    for tile in (outer, scaled, weight):
        cx.release(tile)
    cx.issue('fill', fields['failed'], fields['failed'], 0)
    free = _matvec(cx, moment, raw, True)
    delta = _solve(cx, effective, free, duration)
    response = _matvec(cx, moment, delta)
    cx.issue('mul', response, response, damping)
    cx.issue('sub', raw, raw, response)
    for tile in (free, delta, response, damping):
        cx.release(tile)
    force = fields['actuator_force']
    cx.issue('copy', force, raw)
    for key, left, right in (('force_min', fields['force_min'], force), ('force_max', force, fields['force_max'])):
        mask = cx.binary('greater', left, right)
        cx.issue('copy_if', force, fields[key], mask)
        cx.release(mask)
    inactive = cx.binary('lt', active, 1.)
    zero = cx.binary('fill', force, 0.)
    cx.issue('copy_if', force, zero, inactive)
    cx.release(zero)
    cx.release(inactive)
    generalized = _matvec(cx, moment, force, True)
    cx.issue('copy', fields['qfrc_actuator'], generalized)
    actual = _solve(cx, cx.binary('copy', mass), generalized, duration)
    cx.issue('add', fields['qvel'], fields['qvel'], actual)
    for tile in (generalized, actual, duration):
        cx.release(tile)


def emit(cx, model, constants):
    """Consume writable clock, cache and velocity slots in the caller's Context."""
    reset = cx.temp(*cx.fields['period'].shape, nl.int32)
    _expand(cx, reset, cx.fields['reset'])
    event, due = _clock(cx, reset)
    active = _hold(cx, 'targets', 'target', event, due, reset)
    _integer(cx, 'isub', event, event, cx.fields['delay'])
    valid = _hold(cx, 'history', 'feedback', event, due, reset)
    cx.issue('mul', active, active, valid)
    cx.issue('mul', active, active, cx.fields['enabled'])
    for tile in (event, due, reset, valid):
        cx.release(tile)
    _response(cx, active)
    cx.release(active)


def build(m=None, G=1, *, nv=None, nu=None, nt=1, nh=1):
    """Build for fixed vector sizes and target/history record capacities."""
    if m is not None:
        return m.cache((__name__, G, nt, nh), lambda: build(G=G, nv=m.nv, nu=m.nu, nt=nt, nh=nh))
    if any(type(size) is not int or size < 1 for size in (nu, nv, nt, nh)):
        raise ValueError('expected positive static sizes')
    cx = _conv.Context(G)
    sizes = dict(inertia=(nv, nv), actuator_moment=(nu, nv), qvel=(nv, 1), qfrc_applied=(nv, 1),
                 qfrc_actuator=(nv, 1), time=(1, 1), reset=(1, 1), substep_ticks=(1, 1),
                 tick_seconds=(1, 1), failed=(1, 1))
    for prefix, capacity in (('targets', nt), ('history', nh)):
        sizes[prefix + '_time'] = (capacity, 1)
        for suffix in ('_length', '_velocity'):
            sizes[prefix + suffix] = (nu, capacity)
    for name in BINDING.reads + _OUTPUT:
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), nl.int32 if name in _INT else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(inertia, actuator_moment, qfrc_applied, kp, kd, force_min, force_max, enabled, period, phase,
               delay, substep_ticks, tick_seconds, reset, targets_time, targets_length, targets_velocity,
               history_time, history_length, history_velocity, time, next_sample, target_time, target_length,
               target_velocity, feedback_time, feedback_length, feedback_velocity, qvel):
        inputs = (inertia, actuator_moment, qfrc_applied, kp, kd, force_min, force_max, enabled, period, phase,
                  delay, substep_ticks, tick_seconds, reset, targets_time, targets_length, targets_velocity,
                  history_time, history_length, history_velocity, time, next_sample, target_time, target_length,
                  target_velocity, feedback_time, feedback_length, feedback_velocity, qvel)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=field)
        _execute(slots, ops)
        results = []
        for num in outputs:
            out = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], types)


def _ticks(value, shape, minimum=0):
    array = np.asarray(value)
    if array.dtype.kind not in 'iu' or (array < minimum).any() or (array > np.iinfo(np.int32).max).any():
        raise ValueError('expected ticks in the int32 clock domain')
    return np.broadcast_to(array.astype(np.int64, copy=False), shape)


def _records(samples, nenv, nu, capacity):
    times = np.asarray(samples.time)
    if times.ndim != 2 or times.shape[0] != nenv:
        raise ValueError('expected per-environment timestamps')
    times = _ticks(times, times.shape)
    size = times.shape[1]
    if capacity is None:
        capacity = max(size, 1)
    if size > capacity or capacity < 1 or (times[:, 1:] <= times[:, :-1]).any():
        raise ValueError('expected increasing timestamps within capacity')
    values = []
    for field in samples[1:]:
        array = np.asarray(field, np.float32)
        if array.shape != (nenv, size, nu):
            raise ValueError('expected (nenv, nrecord, nu) values')
        values.append(np.pad(array.swapaxes(1, 2), ((0, 0), (0, 0), (0, capacity - size))))
    return np.pad(times, ((0, 0), (0, capacity - size)), constant_values=-1), *values


def bind(inertia, actuator_moment, qvel, targets, history, kp, kd, period, phase, delay,
         substep_ticks, tick_seconds, state=None, reset_ids=(), force_min=-np.inf,
         force_max=np.inf, enabled=True, qfrc_applied=0, *, nt=None, nh=None):
    """Pack raw records and prior state, optionally padding to fixed build capacities."""
    moment = np.asarray(actuator_moment, np.float32)
    nenv, nu, nv = moment.shape
    shape = (nenv, nu)
    mass = np.asarray(inertia, np.float32)
    if mass.shape != (nenv, nv, nv) or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError('expected symmetric inertia')

    def real(value, dims=shape):
        return np.broadcast_to(np.asarray(value, np.float32), dims)

    period, phase, delay = (_ticks(value, shape) for value in (period, phase, delay))
    ticks = _ticks(substep_ticks, (nenv,), 1)
    seconds = np.asarray(tick_seconds, np.float32)
    if (phase >= period).any() or seconds.ndim or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('expected phase < period and positive duration')
    kp, kd, lower, upper = map(real, (kp, kd, force_min, force_max))
    if (kp < 0).any() or (kd < 0).any() or (lower > upper).any():
        raise ValueError('expected nonnegative gains and ordered limits')
    reset = np.full(nenv, state is None, np.int32)
    if np.size(reset_ids):
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids >= nenv).any():
            raise ValueError('invalid reset_ids')
        reset[ids] = 1
    if state is None:
        empty = Samples(np.full(shape, -1), real(0), real(0))
        state = State(np.zeros(nenv, np.int64), np.zeros(shape, np.int64), empty, empty)
    now = _ticks(state.time, (nenv,))
    remaining = np.iinfo(np.int32).max - now
    if ((reset == 0) & ((ticks > remaining) | (period > remaining[:, None]).any(axis=1))).any():
        raise ValueError('insufficient int32 clock headroom')
    caches = []
    for held in (state.target, state.feedback):
        caches.extend((_ticks(held.time, shape, -1), real(held.length), real(held.velocity)))
    return _Data(nenv, np.float32, mass, moment, real(qfrc_applied, (nenv, nv)), kp, kd, lower, upper,
                 np.broadcast_to(np.asarray(enabled, bool), shape), period, phase, delay, ticks, real(seconds, (nenv,)),
                 reset, *_records(targets, nenv, nu, nt), *_records(history, nenv, nu, nh), now,
                 _ticks(state.next_sample, shape), *caches, real(qvel, (nenv, nv)), np.empty(shape, np.int64),
                 real(0), real(0), real(0, (nenv, nv)), np.empty(nenv, np.int32))


def result(data):
    if data.failed.any():
        raise ValueError('expected positive definite inertia')
    target = Samples(data.target_time, data.target_length, data.target_velocity)
    feedback = Samples(data.feedback_time, data.feedback_length, data.feedback_velocity)
    return Result(State(data.time, data.next_sample, target, feedback), data.sample_count, data.unlimited_force,
                  data.actuator_force, data.qfrc_actuator, data.qvel)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    _, nu, nv = data.actuator_moment.shape
    kernel = build(nv=nv, nu=nu, nt=data.targets_time.shape[1], nh=data.history_time.shape[1])
    return result(kernel.simulate(data))
