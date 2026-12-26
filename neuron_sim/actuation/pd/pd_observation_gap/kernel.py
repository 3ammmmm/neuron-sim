"""Observation history and force-limited coupled implicit PD in one launch."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class ObservationState(NamedTuple):
    last_qpos: np.ndarray
    last_qvel: np.ndarray
    age: np.ndarray
    elapsed: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    remaining: np.ndarray


class GapResult(NamedTuple):
    state: ObservationState
    valid: np.ndarray
    predicted: np.ndarray
    enabled: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray


_HISTORY = ObservationState._fields
_MASKS = ('sample_valid', 'selected', 'valid', 'predicted', 'enabled', 'failed')
_COUNTS = ('max_age', 'recovery_frames', 'old_age', 'old_remaining', 'age', 'remaining')
BINDING = Binding('pd_observation_gap', (
    'inertia', 'sample_pos', 'sample_vel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'timestep',
    'sample_valid', 'max_age', 'recovery_frames', 'qfrc_applied', 'force_min', 'force_max', 'selected',
    *('old_' + name for name in _HISTORY)), (*_HISTORY, *GapResult._fields[1:], 'failed'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _integer(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['GpSimd'] += 1


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('iadd', 'isub'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.add if op == 'iadd' else nl.subtract,
                               engine=nisa.engine.gpsimd)
        else:
            _chol.execute_ops(slots, (instruction,))


def _observe(cx):
    fields = cx.fields
    valid, predicted, enabled = (fields[name] for name in ('valid', 'predicted', 'enabled'))
    age, elapsed, remaining = fields['age'], fields['elapsed'], fields['remaining']
    old_age = fields['old_age']
    cx.issue('mul', valid, fields['sample_valid'], fields['selected'])
    for name in ('sample_pos', 'sample_vel'):
        exponent = cx.binary('mask_bits', fields[name], 0x7f800000)
        cx.issue('lt', exponent, exponent, float('inf'))
        cx.issue('mul', valid, valid, exponent)
        cx.release(exponent)

    one = cx.temp(*age.shape, nl.int32)
    zero = cx.temp(*age.shape, nl.int32)
    cx.issue('fill', one, one, 1)
    cx.issue('fill', zero, zero, 0)
    unseen = cx.binary('lt', old_age, 0.)
    _integer(cx, 'iadd', age, old_age, one)
    cx.issue('copy_if', age, old_age, unseen)
    cx.issue('copy_if', age, zero, valid)
    cx.release(unseen)
    missing = cx.binary('ge', age, 1.)
    cx.issue('mul', missing, missing, fields['selected'])
    count = cx.temp(*age.shape, nl.int32)
    _integer(cx, 'isub', count, age, fields['max_age'])
    cx.issue('lt', predicted, count, 1.)
    cx.issue('mul', predicted, predicted, missing)
    cx.issue('add', enabled, valid, predicted)
    duration = cx.binary('add', fields['old_elapsed'], fields['timestep'])
    cx.issue('fill', elapsed, elapsed, 0.)
    cx.issue('copy_if', elapsed, duration, missing)
    cx.release(duration)
    cx.release(missing)

    restart = cx.binary('ge', old_age, 1.)
    cx.issue('copy', count, fields['old_remaining'])
    cx.issue('copy_if', count, fields['recovery_frames'], restart)
    cx.release(restart)
    blend = cx.binary('ge', count, 2.)
    cx.issue('mul', blend, blend, valid)
    _integer(cx, 'isub', remaining, count, one)
    direct = cx.binary('lt', blend, 1.)
    cx.issue('copy_if', remaining, zero, direct)
    cx.issue('copy_if', count, one, direct)
    cx.release(direct)
    cx.release(zero)
    cx.release(one)
    denominator = cx.binary('copy', count)
    cx.release(count)
    weight = emit_recip(cx, denominator, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    cx.issue('fill', denominator, denominator, 1.)
    cx.issue('sub', denominator, denominator, weight)
    for key in ('pos', 'vel'):
        raw = fields['last_q' + key]
        cx.issue('copy', raw, fields['old_last_q' + key])
        cx.issue('copy_if', raw, fields['sample_' + key], valid)
    for key in ('pos', 'vel'):
        raw, previous, estimate = (fields[prefix + key] for prefix in ('last_q', 'old_q', 'q'))
        mixed = cx.binary('mul', previous, denominator)
        term = cx.binary('mul', raw, weight)
        cx.issue('add', mixed, mixed, term)
        cx.issue('copy', estimate, previous)
        if key == 'pos':
            cx.issue('mul', term, elapsed, fields['last_qvel'])
            cx.issue('add', term, raw, term)
        cx.issue('copy_if', estimate, term if key == 'pos' else raw, predicted)
        cx.issue('copy_if', estimate, raw, valid)
        cx.issue('copy_if', estimate, mixed, blend)
        cx.release(mixed)
        cx.release(term)
    cx.release(weight)
    cx.release(denominator)
    cx.release(blend)
    inactive = cx.binary('lt', fields['selected'], 1.)
    for name in _HISTORY:
        cx.issue('copy_if', fields[name], fields['old_' + name], inactive)
    cx.release(inactive)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            pivot = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', pivot, pivot, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    flag = cx.fields['failed']
    if diagonal is not None:
        cx.issue('copy', flag, failed)
    else:
        cx.issue('copy_if', flag, failed, failed)
    cx.release(failed)
    cx.release(inverse)
    cx.release(matrix)


def emit(cx, model, constants):
    _observe(cx)
    fields = cx.fields
    enabled, dt, load = (fields[name] for name in ('enabled', 'timestep', 'qfrc_applied'))
    force, actual, accel = (fields[name] for name in ('unlimited_force', 'actuator_force', 'qacc'))
    kp, kd, pos, vel, goal, speed = (
        cx.select(enabled, fields[name], 0.) for name in ('kp', 'kd', 'qpos', 'qvel', 'target_qpos', 'target_qvel'))
    cx.issue('sub', goal, goal, pos)
    cx.issue('mul', pos, dt, vel)
    cx.issue('sub', goal, goal, pos)
    cx.issue('mul', force, kp, goal)
    cx.issue('sub', speed, speed, vel)
    cx.issue('mul', speed, kd, speed)
    cx.issue('add', force, force, speed)
    diagonal = cx.binary('mul', dt, kp)
    cx.issue('add', diagonal, kd, diagonal)
    cx.issue('mul', diagonal, dt, diagonal)
    for tile in (kp, kd, pos, vel, goal, speed):
        cx.release(tile)
    cx.issue('add', accel, force, load)
    _solve(cx, accel, diagonal)
    cx.issue('mul', accel, diagonal, accel)
    cx.issue('sub', force, force, accel)
    cx.release(diagonal)
    below = cx.binary('greater', fields['force_min'], force)
    clipped = cx.select(below, fields['force_min'], force)
    cx.release(below)
    above = cx.binary('greater', clipped, fields['force_max'])
    cx.issue('copy_if', clipped, fields['force_max'], above)
    cx.release(above)
    cx.issue('fill', actual, actual, 0.)
    cx.issue('copy_if', actual, clipped, enabled)
    cx.release(clipped)
    cx.issue('add', accel, actual, load)
    _solve(cx, accel)
    inactive = cx.binary('lt', fields['selected'], 1.)
    zero = cx.binary('fill', accel, 0.)
    for tile in (accel, force):
        cx.issue('copy_if', tile, zero, inactive)
    cx.release(zero)
    cx.release(inactive)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size), lambda: build(G=G, nv=size))
    if type(nv) is not int or nv < 1:
        raise ValueError('expected positive nv')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        dtype = nl.int32 if name in _COUNTS else nl.float32
        cx.fields[name] = cx.temp(1 if name == 'failed' else nv, nv if name == 'inertia' else 1, dtype)
    emit(cx, m, ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple((cx.fields[name].slot, nl.int32 if name in _MASKS + _COUNTS else nl.float32)
                    for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, sample_pos, sample_vel, target_qpos, target_qvel, kp, kd, timestep,
               sample_valid, max_age, recovery_frames, qfrc_applied, force_min, force_max, selected,
               old_last_qpos, old_last_qvel, old_age, old_elapsed, old_qpos, old_qvel, old_remaining):
        inputs = (inertia, sample_pos, sample_vel, target_qpos, target_qvel, kp, kd, timestep,
                  sample_valid, max_age, recovery_frames, qfrc_applied, force_min, force_max, selected,
                  old_last_qpos, old_last_qvel, old_age, old_elapsed, old_qpos, old_qvel, old_remaining)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        result = []
        for index, dtype in outputs:
            output = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _MASKS + _COUNTS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep, *, valid, max_age,
         recovery_frames, state=None, qfrc_applied=0, force_min=-np.inf, force_max=np.inf, selected=True):
    """Pack runtime fields. Unselected environments retain history and return zero commands and acceleration."""
    inertia = np.asarray(inertia)
    if inertia.dtype != np.float32 or inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected symmetric float32 inertia batch')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    selected = np.broadcast_to(selected, (shape[0],))[:, None]
    if not (np.isfinite(dt) & (dt > 0)).all() or (np.asarray(kp) < 0).any() or (np.asarray(kd) < 0).any():
        raise ValueError('expected finite positive timestep and nonnegative gains')
    if (np.asarray(force_min) > force_max).any():
        raise ValueError('unordered force limits')
    if state is None:
        zero = np.zeros(shape, np.float32)
        state = ObservationState(zero, zero, np.full(shape, -1, np.int64), zero, zero, zero, np.zeros(shape, np.int64))
    for name, field in zip(_HISTORY, state, strict=True):
        if field.shape != shape or field.dtype != (np.int64 if name in _COUNTS else np.float32):
            raise ValueError('incompatible history')
    values = [inertia]
    inputs = (qpos, qvel, target_qpos, target_qvel, kp, kd, dt, valid, max_age, recovery_frames,
              qfrc_applied, force_min, force_max, selected, *state)
    for name, value in zip(BINDING.reads[1:], inputs, strict=True):
        array = np.broadcast_to(value, shape)
        if name in _COUNTS:
            limit = np.iinfo(np.int32).max - int(name == 'old_age')
            minimum = -1 if name == 'old_age' else 0
            if array.dtype.kind not in 'iu' or (array < minimum).any() or (array > limit).any():
                raise ValueError('frame count out of int32 range')
        elif name in _MASKS:
            if array.dtype != bool:
                raise ValueError('expected boolean mask')
        else:
            array = np.asarray(array, np.float32)
        values.append(array)
    for name in BINDING.writes:
        dtype = bool if name in _MASKS else np.int64 if name in _COUNTS else np.float32
        values.append(np.empty(shape[0] if name == 'failed' else shape, dtype))
    return _Data(shape[0], np.float32, *values)


def unpack(data):
    if data.failed.any():
        raise ValueError('expected positive definite inertia')
    return GapResult(ObservationState(*(getattr(data, name) for name in _HISTORY)),
                     *(getattr(data, name) for name in GapResult._fields[1:]))


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    return unpack(build(nv=data.inertia.shape[1]).simulate(data))
