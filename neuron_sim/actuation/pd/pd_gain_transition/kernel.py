"""Independent float32 state for gain changes in coupled implicit PD."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class History(NamedTuple):
    kp: np.ndarray
    kd: np.ndarray
    enabled: np.ndarray
    actuator_force: np.ndarray
    bias: np.ndarray
    remaining: np.ndarray


class StepResult(NamedTuple):
    bias: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    qpos: np.ndarray
    history: History


BINDING = Binding(
    'pd_gain_transition',
    ('inertia', 'qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied', 'timestep',
     'duration', 'enabled', 'force_min', 'force_max', 'prev_kp', 'prev_kd', 'prev_enabled', 'prev_force',
     'prev_bias', 'prev_remaining'),
    ('bias', 'unlimited_force', 'actuator_force', 'qacc', 'next_qvel', 'next_qpos', 'next_kp', 'next_kd',
     'next_enabled', 'next_bias', 'next_remaining', 'failed'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MASKS = ('enabled', 'prev_enabled', 'next_enabled')


def _seed(cx, denominator):
    return cx.binary('recip_exact', denominator)


def _solve(cx, matrix, rhs, diagonal=None):
    """Accumulate both factorization flags without mutating the original inertia."""
    work = cx.binary('copy', matrix)
    if diagonal is not None:
        for axis in range(rhs.shape[0]):
            entry = work.rows(axis, 1).cols(axis)
            cx.issue('add', entry, entry, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, work)
    cx.issue('copy_if', cx.fields['failed'], failed, failed)
    cx.release(failed)
    _chol.emit_solve(cx, work, inverse, rhs)
    cx.release(inverse)
    cx.release(work)


def emit(cx, model, constants):
    (mass, pos, vel, goal, speed, raw_kp, raw_kd, load, dt, duration, enabled, low, high,
     old_kp, old_kd, was_enabled, delivered, old_bias, old_time) = (cx.fields[name] for name in BINDING.reads)
    (bias, unlimited, force, acc, velocity, position, kp, kd, active, next_bias, left, failed) = (
        cx.fields[name] for name in BINDING.writes)
    cx.issue('fill', failed, failed, 0.)
    cx.issue('copy', active, enabled)
    switch = cx.binary('le', was_enabled, 0)
    for gain, raw, old in ((kp, raw_kp, old_kp), (kd, raw_kd, old_kd)):
        cx.issue('fill', gain, gain, 0.)
        cx.issue('copy_if', gain, raw, enabled)
        for first, second in ((gain, old), (old, gain)):
            changed = cx.binary('greater', first, second)
            cx.issue('add', switch, switch, changed)
            cx.release(changed)

    feedback = cx.binary('sub', goal, pos)
    cx.issue('mul', feedback, feedback, kp)
    damping = cx.binary('sub', speed, vel)
    cx.issue('mul', damping, damping, kd)
    cx.issue('add', feedback, feedback, damping)
    cx.release(damping)
    sampled = cx.select(switch, duration, old_time)
    remaining = cx.select(enabled, sampled, 0.)
    cx.release(sampled)
    offset = cx.binary('sub', delivered, feedback)
    candidate = cx.select(switch, offset, old_bias)
    cx.release(offset)
    cx.release(switch)
    zero = cx.binary('fill', remaining, 0.)
    running = cx.binary('greater', remaining, zero)
    cx.issue('fill', bias, bias, 0.)
    cx.issue('copy_if', bias, candidate, running)
    cx.release(candidate)
    cx.issue('sub', left, remaining, dt)
    negative = cx.binary('greater', zero, left)
    cx.issue('copy_if', left, zero, negative)
    cx.release(negative)
    cx.release(zero)
    inverse = emit_recip_or(cx, remaining, running, 0., seed=_seed, steps=0)
    cx.issue('mul', next_bias, left, inverse)
    cx.issue('mul', next_bias, next_bias, bias)
    for tile in (inverse, remaining, running):
        cx.release(tile)

    cx.issue('add', feedback, feedback, bias)
    diagonal = cx.binary('mul', kp, dt)
    drift = cx.binary('mul', diagonal, vel)
    cx.issue('sub', feedback, feedback, drift)
    cx.release(drift)
    cx.issue('add', diagonal, diagonal, kd)
    cx.issue('mul', diagonal, diagonal, dt)
    predicted = cx.binary('add', feedback, load)
    _solve(cx, mass, predicted, diagonal)
    cx.issue('mul', predicted, diagonal, predicted)
    cx.issue('sub', unlimited, feedback, predicted)
    for tile in (predicted, diagonal, feedback):
        cx.release(tile)
    below = cx.binary('greater', low, unlimited)
    clipped = cx.select(below, low, unlimited)
    cx.release(below)
    above = cx.binary('greater', clipped, high)
    cx.issue('copy_if', clipped, high, above)
    cx.release(above)
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, clipped, enabled)
    cx.release(clipped)
    cx.issue('add', acc, force, load)
    _solve(cx, mass, acc)
    cx.issue('mul', velocity, dt, acc)
    cx.issue('add', velocity, velocity, vel)
    cx.issue('mul', position, dt, velocity)
    cx.issue('add', position, position, pos)


def build(m=None, G=1, *, nv=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError('expected a positive nv')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        rows = 1 if name == 'failed' else nv
        cx.fields[name] = cx.temp(rows, nv if name == 'inertia' else 1, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, m, ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, duration,
               enabled, force_min, force_max, prev_kp, prev_kd, prev_enabled, prev_force, prev_bias, prev_remaining):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, duration,
                  enabled, force_min, force_max, prev_kp, prev_kd, prev_enabled, prev_force, prev_bias, prev_remaining)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else types[index]
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         duration, history=None, *, enabled=True, force_min=-np.inf, force_max=np.inf):
    """Pack one frame. Cold history matches the incoming gains and has no pending time."""
    mass = np.asarray(inertia)
    if (mass.dtype != np.float32 or mass.ndim != 3 or not mass.shape[1]
            or not np.array_equal(mass, mass.swapaxes(1, 2))):
        raise ValueError('expected symmetric float32 inertia batch')
    shape = mass.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != bool or not (np.isfinite(dt) & (dt > 0)).all():
        raise ValueError('expected boolean enabled and positive finite timestep')
    fields = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in
              (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, dt, duration, force_min, force_max)]
    if not all((np.isfinite(fields[index]) & (fields[index] >= 0)).all() for index in (4, 5, 8)):
        raise ValueError('expected finite nonnegative gains and duration')
    if not (fields[-2] <= fields[-1]).all():
        raise ValueError('expected ordered force limits')
    if history is None:
        zero = np.zeros(shape, np.float32)
        history = History(fields[4], fields[5], np.ones(shape, bool), zero, zero, zero)
    previous = [getattr(history, name) for name in History._fields]
    for name, field in zip(History._fields, previous, strict=True):
        if field.shape != shape or field.dtype != (bool if name == 'enabled' else np.float32):
            raise ValueError('history must match current batch and precision')
    outputs = [np.empty(shape, bool if name in _MASKS else np.float32) for name in BINDING.writes[:-1]]
    outputs.append(np.empty(shape[0], bool))
    return _Data(shape[0], np.float32, mass, *fields[:9], enabled, *fields[9:], *previous, *outputs)


def result(data):
    if data.failed.any():
        raise ValueError('expected positive definite inertia')
    history = History(data.next_kp, data.next_kd, data.next_enabled, data.actuator_force.copy(),
                      data.next_bias, data.next_remaining)
    return StepResult(data.bias, data.unlimited_force, data.actuator_force, data.qacc,
                      data.next_qvel, data.next_qpos, history)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    return result(build(nv=data.inertia.shape[1]).simulate(data))
