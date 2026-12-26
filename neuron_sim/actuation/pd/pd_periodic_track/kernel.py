"""Periodic coupled PD. Only the number of axes is static."""

from functools import wraps
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class Phase(NamedTuple):
    angle: np.ndarray
    turns: np.ndarray
    direction: np.ndarray


class History(NamedTuple):
    measured: Phase
    command: Phase
    direction: np.ndarray
    valid: np.ndarray


class StepResult(NamedTuple):
    qpos: np.ndarray
    target_qpos: np.ndarray
    target_turns: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    history: History


_STATE = ('measured_angle', 'measured_turns', 'measured_direction', 'command_angle', 'command_turns',
          'command_direction', 'direction', 'valid')
BINDING = Binding(
    'pd_periodic_track',
    ('inertia', 'qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied', 'timestep',
     'shortest', 'turns', 'period', 'reset', 'force_min', 'force_max', 'enabled', *_STATE),
    ('position', 'target', 'target_turns', 'unlimited_force', 'actuator_force', 'qacc', 'next_qvel',
     *('next_' + name for name in _STATE), 'failed'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MASKS = ('shortest', 'reset', 'enabled', 'valid', 'next_valid', 'failed')
_BITS = 127 - (-149) + 1


def _dtype(name):
    if name in _MASKS:
        return np.bool_
    if name.endswith('turns'):
        return np.int64
    if name.endswith('direction'):
        return np.int8
    return np.float32


def _reduce_bits(slots, body):
    def reduce_bit(index):
        _conv.execute_ops(slots, body)

    nl.fori_loop(0, _BITS, reduce_bit, unroll=False)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'reduce_bits':
            _reduce_bits(slots, dest)
        elif op in ('iadd', 'isub'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.add if op == 'iadd' else nl.subtract,
                               engine=nisa.gpsimd_engine)
        else:
            _chol.execute_ops(slots, ((op, dest, left, right),))


def _integer(cx, op, left, right):
    result = cx.temp(*left.shape, nl.int32)
    cx.ops.append((op, result.ref(), left.ref(), right.ref()))
    cx.instructions['GpSimd'] += 1
    return result


def _scoped(stage):
    """A stage writes caller-owned fields and borrows scratch only until it returns."""
    @wraps(stage)
    def emit_stage(cx, *args):
        live = set(range(len(cx.shapes))) - cx.free
        stage(cx, *args)
        for slot in set(range(len(cx.shapes))) - live - cx.free:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))
    return emit_stage


@_scoped
def _reduce(cx, period, half, values, angles):
    """Binary long division, shared divisor for both streams; no rounded quotient at ties."""
    divisor = cx.binary('copy', period)
    for power in (127, 127, 64, 32, 16, 8, 4, 2, 1):
        finite = cx.binary('lt', divisor, 2.**(128 - power))
        scale = cx.binary('fill', divisor, 2.**power)
        factor = cx.select(finite, scale, 1.)
        cx.issue('mul', divisor, divisor, factor)
        cx.release(scale)
        cx.release(factor)
        cx.release(finite)
    for value, angle in zip(values, angles, strict=True):
        cx.issue('abs', angle, value)
    start = len(cx.ops)
    for angle in angles:
        trial = cx.binary('sub', angle, divisor)
        fits = cx.binary('ge', trial, 0.)
        cx.issue('copy_if', angle, trial, fits)
        cx.release(trial)
        cx.release(fits)
    smaller = cx.binary('scale', divisor, .5)
    more = cx.binary('greater', divisor, period)
    cx.issue('copy_if', divisor, smaller, more)
    cx.release(smaller)
    cx.release(more)
    cx.release(divisor)
    body = tuple(cx.ops[start:])
    cx.ops[start:] = [('reduce_bits', body, None, None)]
    cx.instructions['Vector'] += len(body) * (_BITS - 1)
    for value, angle in zip(values, angles, strict=True):
        negative = cx.binary('lt', value, 0.)
        opposite = cx.binary('neg', angle)
        cx.issue('copy_if', angle, opposite, negative)
        back = cx.binary('sub', angle, period)
        positive_half = cx.binary('ge', cx.binary('sub', angle, half), 0.)
        cx.issue('copy_if', angle, back, positive_half)
        forward = cx.binary('add', angle, period)
        negative_half = cx.binary('lt', cx.binary('add', angle, half), 0.)
        cx.issue('copy_if', angle, forward, negative_half)
        for tile in (negative, opposite, back, positive_half, forward, negative_half):
            cx.release(tile)


def _nearest(cx, delta, half, direction):
    """Use the sign of the previous motion only on exact half-period ties."""
    high = cx.binary('sub', delta, half)
    low = cx.binary('add', delta, half)
    negative = cx.binary('lt', direction, 0.)
    back = cx.select(negative, cx.binary('ge', high, 0.), cx.binary('lt', cx.binary('neg', high), 0.))
    forward = cx.select(negative, cx.binary('lt', low, 0.), cx.binary('le', low, 0.))
    shift = cx.temp(*delta.shape, nl.int32)
    cx.issue('sub', shift, forward, back)
    return shift


def _remember(cx, out, delta, direction):
    result = cx.binary('copy', direction)
    for mask, sign in ((cx.binary('lt', delta, 0.), -1.), (cx.binary('lt', cx.binary('neg', delta), 0.), 1.)):
        cx.issue('copy_if', result, cx.binary('fill', delta, sign), mask)
    cx.issue('copy', out, result)


def _lift(cx, angle, turns, period):
    return cx.binary('add', angle, cx.binary('mul', cx.binary('copy', turns), period))


@_scoped
def _advance(cx, stream, keep, half):
    fields = cx.fields
    angle, turns, out = (fields['next_' + stream + name] for name in ('_angle', '_turns', '_direction'))
    direction = cx.select(keep, cx.binary('copy', fields[stream + '_direction']), 1.)
    previous = cx.select(keep, fields[stream + '_angle'], angle)
    delta = cx.binary('sub', angle, previous)
    shift = _nearest(cx, delta, half, direction)
    old = cx.temp(*angle.shape, nl.int32)
    cx.issue('fill', old, old, 0.)
    cx.issue('copy_if', old, fields[stream + '_turns'], keep)
    cx.issue('copy', turns, _integer(cx, 'iadd', old, shift))
    _remember(cx, out, _lift(cx, delta, shift, fields['period']), direction)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            pivot = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', pivot, pivot, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)
    cx.release(matrix)
    return failed


def _feedback(cx, error):
    fields = cx.fields
    vel, dt, enabled = (fields[name] for name in ('qvel', 'timestep', 'enabled'))
    kp, kd = (cx.select(enabled, fields[name], 0.) for name in ('kp', 'kd'))
    pos = cx.binary('sub', error, cx.binary('mul', dt, vel))
    speed = cx.binary('sub', fields['target_qvel'], vel)
    free = cx.binary('add', cx.binary('mul', kp, pos), cx.binary('mul', kd, speed))
    diag = cx.binary('mul', dt, cx.binary('add', kd, cx.binary('mul', dt, kp)))
    acc, load = fields['qacc'], fields['qfrc_applied']
    cx.issue('add', acc, free, load)
    bad = _solve(cx, acc, diag)
    force = fields['unlimited_force']
    cx.issue('sub', force, free, cx.binary('mul', diag, acc))
    lower, upper = fields['force_min'], fields['force_max']
    bounded = cx.select(cx.binary('greater', lower, force), lower, force)
    cx.issue('copy_if', bounded, upper, cx.binary('greater', bounded, upper))
    submitted = fields['actuator_force']
    cx.issue('fill', submitted, submitted, 0.)
    cx.issue('copy_if', submitted, bounded, enabled)
    cx.issue('add', acc, submitted, load)
    failed = _solve(cx, acc)
    cx.issue('copy_if', failed, bad, bad)
    cx.issue('copy', fields['failed'], failed)
    cx.issue('add', fields['next_qvel'], vel, cx.binary('mul', dt, acc))


@_scoped
def emit(cx, model, constants):
    """Emit in place; lower the loop and the two Cholesky solves using execute_ops."""
    fields = cx.fields
    period = fields['period']
    half = cx.binary('scale', period, .5)
    measured, command = fields['next_measured_angle'], fields['next_command_angle']
    _reduce(cx, period, half, (fields['qpos'], fields['target_qpos']), (measured, command))
    keep = cx.binary('copy', fields['valid'])
    cx.issue('copy_if', keep, cx.binary('fill', keep, 0.), fields['reset'])
    for stream in ('measured', 'command'):
        _advance(cx, stream, keep, half)
    direction = cx.select(keep, cx.binary('copy', fields['direction']), 1.)
    delta = cx.binary('sub', command, measured)
    turns = fields['next_measured_turns']
    nearest = _integer(cx, 'iadd', turns, _nearest(cx, delta, half, direction))
    target = fields['target_turns']
    cx.issue('copy', target, _integer(cx, 'iadd', fields['next_command_turns'], fields['turns']))
    cx.issue('copy_if', target, nearest, fields['shortest'])
    error = _lift(cx, delta, _integer(cx, 'isub', target, turns), period)
    _remember(cx, fields['next_direction'], error, direction)
    cx.issue('fill', fields['next_valid'], fields['next_valid'], 1.)
    cx.issue('copy', fields['position'], _lift(cx, measured, turns, period))
    cx.issue('copy', fields['target'], _lift(cx, command, target, period))
    _feedback(cx, error)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError('expected a positive axis count')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        dtype = nl.float32 if _dtype(name) == np.float32 else nl.int32
        cx.fields[name] = cx.temp(1 if name == 'failed' else nv, nv if name == 'inertia' else 1, dtype)
    emit(cx, m, ())
    ops, shapes, types = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
               shortest, turns, period, reset, force_min, force_max, enabled, measured_angle, measured_turns,
               measured_direction, command_angle, command_turns, command_direction, direction, valid):
        inputs = (inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
                  shortest, turns, period, reset, force_min, force_max, enabled, measured_angle, measured_turns,
                  measured_direction, command_angle, command_turns, command_direction, direction, valid)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.float32 if _dtype(name) == np.float32 else np.int32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:count], dtypes)


def bind(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         *, history=None, shortest=True, turns=0, period=2 * np.pi, reset=False,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Broadcast raw samples and previous state, without choosing any branches."""
    inertia = np.asarray(inertia)
    if inertia.dtype != np.float32 or inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected a symmetric float32 inertia batch')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, np.float32)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    if history is None:
        phase = Phase(0., 0, 1)
        history = History(phase, phase, 1, False)
    values = (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, dt, shortest, turns, period, reset,
              force_min, force_max, enabled, *history.measured, *history.command, history.direction, history.valid)
    fields = {'inertia': inertia}
    for name, value in zip(BINDING.reads[1:], values, strict=True):
        array = np.asarray(value)
        if name in _MASKS and array.dtype != np.bool_:
            raise ValueError('expected boolean masks')
        if name.endswith('turns') and (array.dtype.kind not in 'iu' or (array < -(2**31)).any()
                                       or (array >= 2**31).any()):
            raise ValueError('expected signed int32 representable turn counts')
        fields[name] = np.broadcast_to(array.astype(_dtype(name), copy=False), shape)
    if not all(np.isfinite(fields[name]).all() for name in ('qpos', 'target_qpos', 'period', 'timestep')):
        raise ValueError('expected finite phases, periods and timesteps')
    if (fields['period'] <= 0).any() or (dt <= 0).any() or (fields['force_min'] > fields['force_max']).any():
        raise ValueError('expected positive periods and timesteps and ordered limits')
    if (fields['kp'] < 0).any() or (fields['kd'] < 0).any():
        raise ValueError('expected nonnegative gains')
    for name in BINDING.writes:
        fields[name] = np.empty(shape[:1] if name == 'failed' else shape, _dtype(name))
    return _Data(shape[0], np.float32, **fields)


def unpack(data):
    if data.failed.any():
        raise ValueError('expected positive definite inertia')
    history = History(Phase(data.next_measured_angle, data.next_measured_turns, data.next_measured_direction),
                      Phase(data.next_command_angle, data.next_command_turns, data.next_command_direction),
                      data.next_direction, data.next_valid)
    return StepResult(data.position, data.target, data.target_turns, data.unlimited_force, data.actuator_force,
                      data.qacc, data.next_qvel, history)


def step(*args, **kwargs):
    """Run one frame. Feed the returned history and actual qvel to the next frame."""
    data = bind(*args, **kwargs)
    return unpack(build(nv=data.inertia.shape[1]).simulate(data))
