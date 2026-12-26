"""Joint travel planning and coupled implicit PD on resident NKI tiles."""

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
    'pd_motion_envelope',
    ('inertia', 'qpos', 'qvel', 'desired_qpos', 'desired_qvel', 'previous_qpos', 'previous_qvel',
     'kp', 'kd', 'timestep', 'lower', 'upper', 'velocity_min', 'velocity_max', 'acceleration_min',
     'acceleration_max', 'position_rate', 'velocity_rate', 'position_weight', 'velocity_weight',
     'force_min', 'force_max', 'qfrc_applied'),
    ('feasible', 'target_qpos', 'target_qvel', 'history_qpos', 'history_qvel', 'unlimited_force',
     'actuator_force', 'qacc', 'next_qpos', 'next_qvel'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class StepResult(NamedTuple):
    feasible: np.ndarray
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    history: tuple[np.ndarray, np.ndarray]
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op in ('min', 'max', 'le_pair'):
            func = nl.minimum if op == 'min' else (nl.maximum if op == 'max' else nl.less_equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _pair(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1


def _clip(cx, dst, value, low, high):
    _pair(cx, 'max', dst, value, low)
    _pair(cx, 'min', dst, dst, high)


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _plan(cx):
    fields = cx.fields
    dt, pos, vel = fields['timestep'], fields['qpos'], fields['qvel']
    old_pos, old_vel = fields['previous_qpos'], fields['previous_qvel']
    pos_span = cx.binary('mul_rows', fields['position_rate'], dt)
    vel_span = cx.binary('mul_rows', fields['velocity_rate'], dt)
    inv_dt = emit_recip(cx, dt, seed=_seed, steps=0)

    def boundary(sign, merge, travel, speed, accel):
        limit = cx.binary(sign, old_pos, pos_span)
        _pair(cx, merge, limit, limit, fields[travel])
        bound = cx.binary('sub', limit, pos)
        cx.issue('mul_rows', bound, bound, inv_dt)
        _pair(cx, merge, bound, bound, fields[speed])
        change = cx.binary('mul_rows', fields[accel], dt)
        cx.issue('add', change, vel, change)
        _pair(cx, merge, bound, bound, change)
        cx.issue(sign, change, old_vel, vel_span)
        _pair(cx, merge, bound, bound, change)
        cx.release(change)
        return limit, bound

    pos_min, low = boundary('sub', 'max', 'lower', 'velocity_min', 'acceleration_min')
    pos_max, high = boundary('add', 'min', 'upper', 'velocity_max', 'acceleration_max')
    for tile in (pos_span, vel_span, inv_dt):
        cx.release(tile)
    feasible = fields['feasible']
    _pair(cx, 'le_pair', feasible, low, high)
    weight = cx.binary('mul_rows', fields['position_weight'], dt)
    optimum = cx.binary('sub', fields['desired_qpos'], pos)
    cx.issue('mul', optimum, optimum, weight)
    speed_term = cx.binary('mul', fields['velocity_weight'], fields['desired_qvel'])
    cx.issue('add', optimum, optimum, speed_term)
    cx.release(speed_term)
    cx.issue('mul_rows', weight, weight, dt)
    cx.issue('add', weight, weight, fields['velocity_weight'])
    inverse = emit_recip(cx, weight, seed=_seed, steps=0)
    cx.release(weight)
    cx.issue('mul', optimum, optimum, inverse)
    cx.release(inverse)
    _clip(cx, optimum, optimum, low, high)
    cx.release(low)
    cx.release(high)
    candidate = cx.binary('mul_rows', optimum, dt)
    cx.issue('add', candidate, pos, candidate)
    _clip(cx, candidate, candidate, pos_min, pos_max)
    cx.release(pos_min)
    cx.release(pos_max)
    for name, previous, value in (('qpos', old_pos, candidate), ('qvel', old_vel, optimum)):
        target = fields['target_' + name]
        cx.issue('copy', target, previous)
        cx.issue('copy_if', target, value, feasible)
        cx.issue('copy', fields['history_' + name], target)
        cx.release(value)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            entry = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', entry, entry, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for tile in (matrix, inverse, failed):
        cx.release(tile)


def emit(cx, model, constants):
    """Inputs require SPD inertia; the two solves share scratch, not factors."""
    _plan(cx)
    fields = cx.fields
    dt, pos, vel = fields['timestep'], fields['qpos'], fields['qvel']
    kp, kd, load = fields['kp'], fields['kd'], fields['qfrc_applied']
    raw, force, acc = fields['unlimited_force'], fields['actuator_force'], fields['qacc']
    next_pos, next_vel = fields['next_qpos'], fields['next_qvel']
    cx.issue('sub', raw, fields['target_qpos'], pos)
    cx.issue('mul_rows', acc, vel, dt)
    cx.issue('sub', raw, raw, acc)
    cx.issue('mul', raw, raw, kp)
    cx.issue('sub', acc, fields['target_qvel'], vel)
    cx.issue('mul', acc, acc, kd)
    cx.issue('add', raw, raw, acc)
    diag = cx.binary('mul_rows', kp, dt)
    cx.issue('add', diag, kd, diag)
    cx.issue('mul_rows', diag, diag, dt)
    cx.issue('add', acc, raw, load)
    _solve(cx, acc, diag)
    cx.issue('mul', acc, diag, acc)
    cx.release(diag)
    cx.issue('sub', raw, raw, acc)
    _clip(cx, force, raw, fields['force_min'], fields['force_max'])
    cx.issue('add', acc, force, load)
    _solve(cx, acc)
    cx.issue('mul_rows', next_vel, acc, dt)
    cx.issue('add', next_vel, vel, next_vel)
    cx.issue('mul_rows', next_pos, next_vel, dt)
    cx.issue('add', next_pos, pos, next_pos)


def build(m=None, G=1, *, nv=None) -> _conv.Kernel:
    if m is not None:
        size = m.nv if nv is None else nv
        return m.cache((__name__, G, size), lambda: build(G=G, nv=size))
    if type(nv) is not int or nv < 1:
        raise ValueError('Expected positive nv')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(1 if name == 'timestep' else nv, nv if name == 'inertia' else 1)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel, kp, kd,
               timestep, lower, upper, velocity_min, velocity_max, acceleration_min, acceleration_max,
               position_rate, velocity_rate, position_weight, velocity_weight, force_min, force_max, qfrc_applied):
        inputs = (inertia, qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel, kp, kd,
                  timestep, lower, upper, velocity_min, velocity_max, acceleration_min, acceleration_max,
                  position_rate, velocity_rate, position_weight, velocity_weight, force_min, force_max, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _execute(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[0] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])


def bind(inertia, qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel, kp, kd,
         timestep, lower, upper, velocity_min, velocity_max, acceleration_min, acceleration_max,
         position_rate, velocity_rate, *, position_weight=1, velocity_weight=1, force_min=-np.inf,
         force_max=np.inf, qfrc_applied=0):
    """Broadcast runtime fields without computing any planning or feedback quantities."""
    inertia = np.asarray(inertia, np.float32)
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('Expected symmetric inertia batch')
    shape = inertia.shape[:2]
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    values = locals()
    fields = {name: np.broadcast_to(np.asarray(values[name], np.float32),
                                    (shape[0], 1) if name == 'timestep' else shape) for name in BINDING.reads[1:]}
    if any(not np.isfinite(value).all() for name, value in fields.items() if name not in ('force_min', 'force_max')):
        raise ValueError('Expected finite planning inputs')
    nonnegative = ('kp', 'kd', 'position_rate', 'velocity_rate', 'position_weight', 'velocity_weight')
    if (timestep <= 0).any() or any((fields[name] < 0).any() for name in nonnegative):
        raise ValueError('Expected positive step and nonnegative gains, rates and weights')
    if ((fields['position_weight'] == 0) & (fields['velocity_weight'] == 0)).any():
        raise ValueError('Expected positive weight sum')
    for low, high in (('lower', 'upper'), ('velocity_min', 'velocity_max'),
                      ('acceleration_min', 'acceleration_max'), ('force_min', 'force_max')):
        if not (fields[low] <= fields[high]).all():
            raise ValueError('Expected ordered bounds')
    outputs = [np.empty(shape, bool if name == 'feasible' else np.float32) for name in BINDING.writes]
    return _Data(shape[0], np.float32, inertia, *fields.values(), *outputs)


def step(*args, G=1, **kwargs) -> StepResult:
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1], G=G).simulate(data)
    return StepResult(result.feasible, result.target_qpos, result.target_qvel,
                      (result.history_qpos, result.history_qvel), result.unlimited_force,
                      result.actuator_force, result.qacc, result.next_qpos, result.next_qvel)
