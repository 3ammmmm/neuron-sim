"""Timestamped feedback and two coupled solves in one resident NKI kernel."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class History(NamedTuple):
    ring: np.ndarray
    cursor: np.ndarray
    length: np.ndarray


class Result(NamedTuple):
    history: History
    index: np.ndarray
    measurement_time: np.ndarray
    measured_qpos: np.ndarray
    measured_qvel: np.ndarray
    stale: np.ndarray
    valid: np.ndarray
    feedback_qpos: np.ndarray
    feedback_qvel: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    delta_qvel: np.ndarray
    qvel: np.ndarray


BINDING = Binding(
    'pd_measurement_delay',
    ('inertia', 'qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied',
     'timestep', 'time', 'delay', 'ring', 'cursor', 'length', 'max_age', 'active', 'reset',
     'force_min', 'force_max', 'enabled'),
    ('next_ring', 'next_cursor', 'next_length', *Result._fields[1:-1], 'next_qvel'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_SCALARS = {'timestep', 'time', 'cursor', 'length', 'active', 'reset', 'next_cursor', 'next_length'}
_INTS = {'cursor', 'length', 'next_cursor', 'next_length', 'index'}
_MASKS = {'active', 'reset', 'enabled', 'stale', 'valid'}


def _history(cx, nv, capacity):
    fields = cx.fields
    width = 1 + 2 * nv
    cursor, length = fields['next_cursor'], fields['next_length']
    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    for dest, name in ((cursor, 'cursor'), (length, 'length')):
        cx.issue('copy', dest, fields[name])
        cx.issue('copy_if', dest, zero, fields['reset'])
    write = cx.temp(1, 1, nl.int32)
    cx.issue('copy', write, cursor)
    cx.issue('add', cursor, cursor, fields['active'])
    wrap = cx.binary('ge', cursor, capacity)
    cx.issue('copy_if', cursor, zero, wrap)
    cx.release(wrap)
    cx.release(zero)
    grow = cx.binary('lt', length, capacity)
    increment = cx.temp(1, 1, nl.int32)
    cx.issue('add', increment, length, fields['active'])
    cx.issue('copy_if', length, increment, grow)
    cx.release(increment)
    cx.release(grow)

    frame = cx.temp(width, 1)
    cx.issue('copy', frame.rows(0, 1), fields['time'])
    cx.issue('copy', frame.rows(1, nv), fields['qpos'])
    cx.issue('copy', frame.rows(1 + nv, nv), fields['qvel'])
    ones = cx.binary('fill', frame, 1.)
    clear = cx.binary('mul_rows', ones, fields['reset'])
    empty = cx.binary('fill', frame, 0.)
    index, stamp = fields['index'], fields['measurement_time']
    pos, vel = fields['measured_qpos'], fields['measured_qvel']
    cx.issue('fill', index, index, -1)
    for dest in (stamp, pos, vel):
        cx.issue('fill', dest, dest, 0.)
    found = fields['valid']
    cx.issue('fill', found, found, 0.)
    slot = cx.temp(nv, 1, nl.int32)
    distance = cx.temp(1, 1, nl.int32)
    wrapped = cx.temp(1, 1, nl.int32)
    axes = ones.rows(0, nv)
    for number in range(capacity):
        row = fields['next_ring'].rows(number * width, width)
        cx.issue('copy', row, fields['ring'].rows(number * width, width))
        cx.issue('copy_if', row, empty, clear)
        cx.issue('fill', slot, slot, number)
        cx.issue('sub', distance, write, slot.rows(0, 1))
        match = cx.binary('le', distance, 0)
        nonnegative = cx.binary('ge', distance, 0)
        cx.issue('mul', match, match, nonnegative)
        cx.issue('mul', match, match, fields['active'])
        mask = cx.binary('mul_rows', ones, match)
        cx.issue('copy_if', row, frame, mask)
        for tile in (mask, match, nonnegative):
            cx.release(tile)

        cx.issue('offset', distance, cursor, -1 - number)
        negative = cx.binary('lt', distance, 0)
        cx.issue('offset', wrapped, distance, capacity)
        cx.issue('copy_if', distance, wrapped, negative)
        cx.release(negative)
        occupied = cx.binary('greater', length, distance)
        candidate = cx.binary('mul_rows', axes, row.rows(0, 1))
        age = cx.binary('sub', fields['time'], row.rows(0, 1))
        ages = cx.binary('mul_rows', axes, age)
        too_recent = cx.binary('greater', fields['delay'], ages)
        newer = cx.binary('greater', candidate, stamp)
        reject = cx.binary('sub', axes, newer)
        cx.issue('mul', reject, reject, found)
        cx.issue('add', reject, reject, too_recent)
        take = cx.binary('le', reject, 0.)
        cx.issue('mul_rows', take, take, occupied)
        for dest, source in ((index, slot), (stamp, candidate), (pos, row.rows(1, nv)),
                             (vel, row.rows(1 + nv, nv)), (found, axes)):
            cx.issue('copy_if', dest, source, take)
        for tile in (occupied, candidate, age, ages, too_recent, newer, reject, take):
            cx.release(tile)
    now = cx.binary('mul_rows', axes, fields['time'])
    cx.issue('sub', now, now, stamp)
    stale = fields['stale']
    cx.issue('greater', stale, now, fields['max_age'])
    cx.issue('mul', stale, stale, found)
    cx.issue('sub', found, found, stale)
    for dest, source in ((fields['feedback_qvel'], vel), (fields['feedback_qpos'], pos)):
        cx.issue('fill', dest, dest, 0.)
        cx.issue('copy_if', dest, source, found)
    cx.issue('mul', now, now, fields['feedback_qvel'])
    cx.issue('add', fields['feedback_qpos'], fields['feedback_qpos'], now)
    for tile in (now, write, frame, ones, clear, empty, slot, distance, wrapped):
        cx.release(tile)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            pivot = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', pivot, pivot, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for tile in (inverse, failed, matrix):
        cx.release(tile)


def emit(cx, model, constants=()):
    fields = cx.fields
    nv = fields['qvel'].shape[0]
    _history(cx, nv, fields['ring'].shape[0] // (1 + 2 * nv))
    drive = cx.binary('mul', fields['valid'], fields['enabled'])
    kp = cx.select(drive, fields['kp'], 0.)
    kd = cx.select(drive, fields['kd'], 0.)
    dt, vel = fields['timestep'], fields['feedback_qvel']
    free, force, delta = fields['unlimited_force'], fields['actuator_force'], fields['delta_qvel']
    cx.issue('sub', free, fields['target_qpos'], fields['feedback_qpos'])
    cx.issue('mul_rows', force, vel, dt)
    cx.issue('sub', free, free, force)
    cx.issue('mul', free, free, kp)
    cx.issue('sub', force, fields['target_qvel'], vel)
    cx.issue('mul', force, force, kd)
    cx.issue('add', free, free, force)
    diagonal = cx.binary('mul_rows', kp, dt)
    cx.issue('add', diagonal, diagonal, kd)
    cx.issue('mul_rows', diagonal, diagonal, dt)
    cx.release(kp)
    cx.release(kd)
    cx.issue('add', delta, free, fields['qfrc_applied'])
    _solve(cx, delta, diagonal)
    cx.issue('mul', delta, delta, diagonal)
    cx.release(diagonal)
    cx.issue('sub', free, free, delta)
    below = cx.binary('greater', fields['force_min'], free)
    clipped = cx.select(below, fields['force_min'], free)
    cx.issue('greater', below, clipped, fields['force_max'])
    cx.issue('copy_if', clipped, fields['force_max'], below)
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, clipped, drive)
    for tile in (drive, below, clipped):
        cx.release(tile)
    cx.issue('add', delta, force, fields['qfrc_applied'])
    _solve(cx, delta)
    cx.issue('mul_rows', delta, delta, dt)
    cx.issue('add', fields['next_qvel'], fields['qvel'], delta)


def build(m=None, G=1, *, nv=None, capacity=1):
    if m is not None:
        return m.cache((__name__, G, capacity), lambda: build(G=G, nv=m.nv, capacity=capacity))
    if any(type(size) is not int or size < 1 for size in (nv, capacity)):
        raise ValueError('expected positive integer nv and capacity')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        rows = 1 if name in _SCALARS else nv
        if name in ('ring', 'next_ring'):
            rows = capacity * (1 + 2 * nv)
        cx.fields[name] = cx.temp(rows, nv if name == 'inertia' else 1, nl.int32 if name in _INTS else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple((cx.fields[name].slot, nl.int32 if name in _MASKS | _INTS else nl.float32)
                    for name in BINDING.writes)
    inputs = tuple(np.int32 if name in _MASKS | _INTS else np.float32 for name in BINDING.reads)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, time,
               delay, ring, cursor, length, max_age, active, reset, force_min, force_max, enabled):
        args = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, time,
                delay, ring, cursor, length, max_age, active, reset, force_min, force_max, enabled)
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, arg in enumerate(args):
            nisa.dma_copy(dst=slots[num], src=arg)
        _chol.execute_ops(slots, ops)
        result = []
        for num, dtype in outputs:
            out = nl.ndarray(shapes[num], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], inputs)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         time, delay, history, *, max_age=np.inf, active=None, reset_ids=(),
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Pack raw float32 inputs. History times must increase between resets; inertia must be SPD."""
    inertia = np.asarray(inertia)
    if inertia.ndim != 3 or inertia.dtype != np.float32 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected symmetric float32 inertia batch')
    nenv, nv, _ = inertia.shape
    ring, cursor, length = history
    if ring.ndim != 3 or ring.shape[::2] != (nenv, 1 + 2 * nv) or ring.dtype != np.float32 or not ring.shape[1]:
        raise ValueError('incompatible history ring')
    for values, limit in ((cursor, ring.shape[1] - 1), (length, ring.shape[1])):
        if values.shape != (nenv,) or values.dtype.kind not in 'iu' or (values < 0).any() or (values > limit).any():
            raise ValueError('invalid history metadata')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or (ids < 0).any() or (ids >= nenv).any():
        raise ValueError('invalid reset_ids')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.int64)] = True
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError('expected boolean active vector')
    inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, time,
              delay, ring, cursor, length, max_age, active, reset, force_min, force_max, enabled)
    values = dict(zip(BINDING.reads, inputs, strict=True))
    arrays = []
    for name in BINDING.reads + BINDING.writes:
        shape = (nenv,) if name in _SCALARS else (nenv, nv)
        if name in ('ring', 'next_ring'):
            shape = ring.shape
        if name == 'inertia':
            shape = inertia.shape
        dtype = bool if name in _MASKS else np.int32 if name in _INTS else np.float32
        arrays.append(np.broadcast_to(np.asarray(values[name], dtype), shape) if name in BINDING.reads
                      else np.empty(shape, dtype))
    data = _Data(nenv, np.float32, *arrays)
    if ((data.timestep <= 0).any() or (data.kp < 0).any() or (data.kd < 0).any()
            or (data.force_min > data.force_max).any()):
        raise ValueError('invalid timestep, gains or force limits')
    if not (np.isfinite(data.time).all() and np.isfinite(data.delay).all() and
            (data.delay >= 0).all() and (data.max_age >= 0).all()):
        raise ValueError('invalid time or measurement age')
    previous = ring[np.arange(nenv), data.cursor - 1, 0]
    if ((length > 0) & ~reset & ((data.time < previous) | (active & (data.time == previous)))).any():
        raise ValueError('expected increasing measurement times between resets')
    return data


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.qvel.shape[1], capacity=data.ring.shape[1]).simulate(data)
    history = History(result.next_ring, result.next_cursor, result.next_length)
    return Result(history, *(getattr(result, name) for name in BINDING.writes[3:]))
