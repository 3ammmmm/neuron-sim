"""Runtime quintic replanning and coupled implicit drive on resident tiles."""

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
    'pd_replan',
    ('inertia', 'qpos', 'qvel', 'previous', 'goal_qpos', 'goal_qvel', 'goal_qacc', 'duration', 'kp', 'kd',
     'timestep', 'force_min', 'force_max', 'enabled', 'qfrc_bias', 'qfrc_applied'),
    ('target_qpos', 'target_qvel', 'target_qacc', 'feedforward_force', 'unlimited_force', 'actuator_force',
     'qacc', 'committed', 'failed'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class History(NamedTuple):
    start: tuple
    goal: tuple
    duration: np.ndarray
    elapsed: np.ndarray
    current: tuple


class StepResult(NamedTuple):
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    target_qacc: np.ndarray
    feedforward_force: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    history: History


def _advance(cx):
    fields = cx.fields
    duration = fields['duration']
    size = duration.shape[0]
    old, new = ([fields[name].rows(index * size, size) for index in range(11)]
                for name in ('previous', 'committed'))
    goal = tuple(fields[name] for name in BINDING.reads[4:7])
    changed = cx.temp(size, 1)
    cx.issue('fill', changed, changed, 0.)
    for index, value in enumerate((*goal, duration), 3):
        cx.issue('copy', new[index], value)
        for left, right in ((value, old[index]), (old[index], value)):
            mask = cx.binary('greater', left, right)
            cx.issue('copy_if', changed, mask, mask)
            cx.release(mask)
    for index in range(3):
        cx.issue('copy', new[index], old[index])
        cx.issue('copy_if', new[index], old[8 + index], changed)
    elapsed = new[7]
    cx.issue('add', elapsed, old[7], fields['timestep'])
    cx.issue('copy_if', elapsed, fields['timestep'], changed)
    cx.release(changed)
    running = cx.binary('greater', duration, elapsed)
    span = cx.select(running, duration, 1.)
    time = cx.select(running, elapsed, 0.)
    cx.issue('copy', elapsed, duration)
    cx.issue('copy_if', elapsed, time, running)
    _sample(cx, new[:3], goal, time, span, running)
    for index, name in enumerate(BINDING.writes[:3]):
        cx.issue('copy', new[8 + index], fields[name])
    for tile in (running, span, time):
        cx.release(tile)


def _sample(cx, start, goal, time, span, running):
    """Share normalized phase products across the three Hermite derivatives."""
    scratch = []

    def operation(op):
        def apply(left, right):
            result = cx.binary(op, left, right)
            scratch.append(result)
            return result
        return apply

    add, sub, mul, scale, offset = map(operation, ('add', 'sub', 'mul', 'scale', 'offset'))
    inverse = emit_recip(cx, span, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    phase = mul(time, inverse)
    rest = offset(scale(phase, -1.), 1.)
    product = mul(phase, rest)
    product2 = mul(product, product)
    phase2, rest2 = mul(phase, phase), mul(rest, rest)
    pos, vel, acc = start
    end_pos, end_vel, end_acc = goal
    delta = sub(end_pos, pos)
    left, right = mul(vel, rest2), mul(end_vel, phase2)
    first, last = mul(acc, rest), mul(end_acc, phase)
    span_product = mul(span, product)

    def commit(index, value):
        target = cx.fields[BINDING.writes[index]]
        cx.issue('copy', target, goal[index])
        cx.issue('copy_if', target, value, running)
        for tile in scratch:
            cx.release(tile)
        scratch.clear()

    shared = scratch.copy()
    scratch.clear()
    blend = offset(mul(rest, offset(scale(rest, 6.), 3.)), 1.)
    position = add(pos, mul(mul(delta, mul(phase2, phase)), blend))
    tangent = sub(mul(left, offset(scale(phase, 3.), 1.)), mul(right, offset(scale(rest, 3.), 1.)))
    curvature = mul(mul(scale(mul(span, span), .5), product2), add(first, last))
    commit(0, add(add(position, mul(span_product, tangent)), curvature))

    def quadratic(value, slope, intercept):
        return offset(mul(value, offset(scale(value, slope), intercept)), 1.)

    velocity = mul(mul(scale(product2, 30.), delta), inverse)
    velocity = add(add(velocity, mul(left, quadratic(phase, -15., 2.))), mul(right, quadratic(rest, -15., 2.)))
    bend = sub(mul(first, offset(scale(phase, -5.), 2.)), mul(last, offset(scale(rest, -5.), 2.)))
    commit(1, add(velocity, mul(scale(span_product, .5), bend)))

    accel = mul(mul(mul(scale(product, 60.), sub(rest, phase)), delta), mul(inverse, inverse))
    slope = sub(mul(end_vel, offset(scale(rest, -5.), 3.)), mul(vel, offset(scale(phase, -5.), 3.)))
    accel = add(accel, mul(mul(scale(product, 12.), slope), inverse))
    commit(2, add(add(accel, mul(first, quadratic(phase, 10., -8.))), mul(last, quadratic(rest, 10., -8.))))
    for tile in (*shared, inverse):
        cx.release(tile)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for index in range(matrix.shape[0]):
            pivot = matrix.rows(index, 1).cols(index)
            cx.issue('add', pivot, pivot, diagonal.rows(index, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    flag = cx.fields['failed']
    if diagonal is not None:
        cx.issue('copy', flag, failed)
    else:
        cx.issue('copy_if', flag, failed, failed)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for tile in (matrix, inverse, failed):
        cx.release(tile)


def emit(cx, model, constants):
    _advance(cx)
    fields = cx.fields
    mass, pos, vel = (fields[name] for name in BINDING.reads[:3])
    dt, lower, upper, active, bias, applied = (fields[name] for name in BINDING.reads[10:])
    target, speed, accel, feed, raw, force, response = (fields[name] for name in BINDING.writes[:7])
    size = mass.shape[0]
    products = cx.temp(size, size)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, products, size, size, size, 1),
                  _chol._pattern(cx, mass, size, size, size, 1), _chol._pattern(cx, accel, size, size, 0, 1))
    cx.issue('sum_cols', raw, products)
    cx.release(products)
    cx.issue('add', raw, raw, bias)
    cx.issue('fill', feed, feed, 0.)
    cx.issue('copy_if', feed, raw, active)
    kp, kd = (cx.binary('mul', fields[name], active) for name in ('kp', 'kd'))
    cx.issue('mul', force, dt, vel)
    cx.issue('sub', raw, target, pos)
    cx.issue('sub', raw, raw, force)
    cx.issue('mul', raw, raw, kp)
    cx.issue('add', raw, feed, raw)
    cx.issue('sub', force, speed, vel)
    cx.issue('mul', force, force, kd)
    cx.issue('add', raw, raw, force)
    diagonal = cx.binary('mul', dt, kp)
    cx.issue('add', diagonal, kd, diagonal)
    cx.issue('mul', diagonal, dt, diagonal)
    cx.release(kp)
    cx.release(kd)
    load = cx.binary('sub', applied, bias)
    cx.issue('add', response, raw, load)
    _solve(cx, response, diagonal)
    cx.issue('mul', response, diagonal, response)
    cx.release(diagonal)
    cx.issue('sub', raw, raw, response)
    below = cx.binary('greater', lower, raw)
    clipped = cx.select(below, lower, raw)
    cx.issue('greater', below, clipped, upper)
    cx.issue('copy_if', clipped, upper, below)
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, clipped, active)
    cx.release(below)
    cx.release(clipped)
    cx.issue('add', response, force, load)
    cx.release(load)
    _solve(cx, response)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if not isinstance(nv, int) or nv < 1:
        raise ValueError('Expected positive nv')
    cx = _conv.Context(G)
    shapes = {'inertia': (nv, nv), 'previous': (11 * nv, 1), 'committed': (11 * nv, 1), 'failed': (1, 1)}
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*shapes.get(name, (nv, 1)))
    emit(cx, m, ())
    slots_shape, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    dtypes = tuple(np.int32 if name == 'enabled' else np.float32 for name in BINDING.reads)

    @nki.jit
    def kernel(inertia, qpos, qvel, previous, goal_qpos, goal_qvel, goal_qacc, duration, kp, kd, timestep,
               force_min, force_max, enabled, qfrc_bias, qfrc_applied):
        inputs = (inertia, qpos, qvel, previous, goal_qpos, goal_qvel, goal_qacc, duration, kp, kd, timestep,
                  force_min, force_max, enabled, qfrc_bias, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in slots_shape]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(slots_shape[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, slots_shape[:len(dtypes)], dtypes)


def bind(inertia, qpos, qvel, history, goal_qpos, goal_qvel, goal_qacc, duration, kp, kd, timestep,
         *, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_bias=0, qfrc_applied=0):
    """Pack a fresh command and the previous device history, without advancing either."""
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError('Expected a symmetric inertia batch')
    shape = mass.shape[:2]

    def field(value, dtype=np.float32):
        return np.broadcast_to(np.asarray(value, dtype), shape)

    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    command = tuple(map(field, (goal_qpos, goal_qvel, goal_qacc, duration)))
    if hasattr(history, 'current'):
        prior = (*history.start, *history.goal, history.duration, history.elapsed, *history.current)
    else:
        pos, vel, acc = history
        prior = (pos, vel, acc, *command, 0, pos, vel, acc)
    previous = np.stack(tuple(map(field, prior)), axis=1)
    if not all(np.isfinite(value).all() for value in (*command, previous, dt)):
        raise ValueError('Expected finite trajectory data')
    if (dt <= 0).any() or (command[-1] < 0).any() or (field(kp) < 0).any() or (field(kd) < 0).any():
        raise ValueError('Expected positive timestep and nonnegative duration and gains')
    if (field(force_min) > field(force_max)).any():
        raise ValueError('Expected ordered force limits')
    return _Data(shape[0], np.float32, mass, field(qpos), field(qvel), previous, *command, field(kp), field(kd),
                 field(dt), field(force_min), field(force_max), field(enabled, np.bool_), field(qfrc_bias),
                 field(qfrc_applied), *(np.empty(shape, np.float32) for _ in range(7)), np.empty_like(previous),
                 np.empty(shape[0], np.int32))


def unpack(data):
    if data.failed.any():
        raise ValueError('Expected positive definite inertia')
    state = tuple(data.committed[:, index] for index in range(11))
    history = History(state[:3], state[3:6], state[6], state[7], state[8:])
    return StepResult(*(getattr(data, name) for name in BINDING.writes[:7]), history)


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    return unpack(build(nv=data.inertia.shape[1]).simulate(data))
