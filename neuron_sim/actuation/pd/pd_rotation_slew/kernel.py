"""Parent-frame ball reference slew and local implicit feedback in one launch."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'pd_rotation_slew',
    ('inertia', 'qpos', 'qvel', 'command', 'previous_qpos', 'previous_qvel', 'kp', 'kd', 'timestep',
     'velocity_max', 'acceleration_max', 'reset', 'force_min', 'force_max', 'enabled', 'qfrc_applied'),
    ('target_qpos', 'target_qvel', 'rotation_error', 'unlimited_force', 'actuator_force', 'qacc', 'valid',
     'history_qpos', 'history_qvel'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_SCALARS = ('timestep', 'velocity_max', 'acceleration_max', 'reset')
_MASKS = ('reset', 'enabled', 'valid')


class StepResult(NamedTuple):
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    rotation_error: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    valid: np.ndarray
    history: tuple[np.ndarray, np.ndarray]


def _shape(name):
    if name == 'inertia':
        return (3, 3)
    if name in _SCALARS:
        return (1,)
    return (4,) if name.endswith('qpos') or name == 'command' else (3,)


def bind(inertia, qpos, qvel, command, previous_qpos, previous_qvel, kp, kd, timestep,
         velocity_max, acceleration_max, *, reset=False, force_min=-np.inf, force_max=np.inf,
         enabled=True, qfrc_applied=0):
    """Pack inputs; assumes SPD inertia and valid in-range non-reset state."""
    values = locals()
    if np.shape(inertia)[1:] != (3, 3) or np.asarray(inertia).dtype != np.float32:
        raise ValueError('expected float32 inertia of shape (nenv, 3, 3)')
    count = len(inertia)
    fields = {}
    for name in BINDING.reads + BINDING.writes:
        dtype = np.bool_ if name in _MASKS else np.float32
        shape = (count, *_shape(name))
        if name in BINDING.reads:
            value = np.asarray(values[name], dtype=dtype)
            if name in _SCALARS and value.ndim == 1:
                value = value[:, None]
            fields[name] = np.broadcast_to(value, shape)
        else:
            fields[name] = np.empty(shape, dtype)
    return _Data(count, np.float32, **fields)


def step(*args, **kwargs):
    result = build().simulate(bind(*args, **kwargs))
    return StepResult(*(getattr(result, name) for name in BINDING.writes[:7]),
                      (result.history_qpos, result.history_qvel))


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no)
    for col in range(yes.shape[1]):
        cx.issue('copy_if', result.cols(col), yes.cols(col), mask)
    return result


def _unit(cx, quat):
    """Scale by a power of two before squaring, even for non-unit commands."""
    op = cx.binary
    magnitude = op('abs', quat)
    negative = cx.temp(1, 1)
    cx.issue('min_cols', negative, op('neg', magnitude))
    largest = op('neg', negative)
    exponent = op('mask_bits', largest, 0x7f800000)
    safe = cx.select(op('lt', exponent, 2.**-126), op('fill', exponent, 2.**-126), exponent)
    scaled = _math._scale(cx, emit_recip(cx, safe), quat)
    ordinary = op('mul', op('ge', largest, .5), op('le', largest, 1.))
    bounded = _choose(cx, ordinary, quat, scaled)
    square = cx.temp(1, 1)
    _math._products(cx, square, ((bounded.cols(col), bounded.cols(col)) for col in range(4)))
    unit = op('le', op('abs', op('offset', square, -1.)), 0.)
    inverse = cx.select(unit, op('fill', square, 1.), emit_rsqrt(cx, square))
    return _math._scale(cx, inverse, bounded)


def _arc(cx, relative):
    """Select the hemisphere; break exact half-turn ties by first largest component."""
    op = cx.binary
    scalar, vector = relative.cols(0), relative.cols(1, 3)
    pivot = vector.cols(0)
    for col in (1, 2):
        candidate = vector.cols(col)
        pivot = cx.select(op('greater', op('abs', candidate), op('abs', pivot)), candidate, pivot)
    key = cx.select(op('le', op('abs', scalar), 0.), pivot, scalar)
    signed = _choose(cx, op('lt', key, 0.), op('neg', vector), vector)
    axis, length = emit_normalize3(cx, signed)
    return axis, op('scale', emit_atan2(cx, length, op('abs', scalar)), 2.)


def _align(cx, quat, reference):
    dot = cx.temp(1, 1)
    cx.issue('sum_cols', dot, cx.binary('mul', quat, reference))
    return _choose(cx, cx.binary('lt', dot, 0.), cx.binary('neg', quat), quat)


def _approach(cx, angle, dt, budget):
    """Nearest integer to sqrt(2*ratio+1/4); adjacent plans agree at ties."""
    op = cx.binary
    speed = op('mul', angle, emit_recip(cx, dt))
    ratio = op('mul', speed, emit_recip_or(cx, budget, op('lt', op('neg', budget), 0.), 0.))
    radicand = op('offset', op('scale', ratio, 2.), .25)
    root = op('mul', radicand, emit_rsqrt(cx, radicand))
    rounded = op('offset', op('offset', root, 2.**23), -(2.**23))
    count = cx.select(op('ge', root, 2.**23), root, rounded)
    count = cx.select(op('ge', count, 1.), count, 1.)
    extra = op('mul', budget, op('scale', op('offset', count, -1.), .5))
    planned = op('add', op('mul', speed, emit_recip(cx, count)), extra)
    approach = cx.select(op('le', count, 1.), speed, planned)
    single = op('le', op('abs', op('sub', approach, speed)), 0.)
    return approach, single


def _reference(cx, current):
    field, op = cx.fields, cx.binary
    reset, dt, vmax = (field[name] for name in ('reset', 'timestep', 'velocity_max'))
    previous = _unit(cx, _choose(cx, reset, current, field['previous_qpos']))
    goal = _unit(cx, _choose(cx, reset, current, field['command']))
    zero = op('fill', field['previous_qvel'], 0.)
    velocity = _choose(cx, reset, zero, field['previous_qvel'])
    axis, angle = _arc(cx, _math.emit_quat_mul(cx, goal, _math.emit_quat_inv(cx, previous)))
    budget = op('mul', dt, field['acceleration_max'])
    approach, arrives = _approach(cx, angle, dt, budget)
    limited = op('greater', approach, vmax)
    desired = _math._scale(cx, cx.select(limited, vmax, approach), axis)
    change = op('sub', desired, velocity)
    _, distance = emit_normalize3(cx, change)
    braking = op('greater', distance, budget)
    fraction = op('mul', budget, emit_recip_or(cx, distance, braking, 0.))
    bounded = _math.emit_scale_add(cx, velocity, fraction, change)
    speed = _choose(cx, reset, zero, _choose(cx, braking, bounded, desired))
    spin, rate = emit_normalize3(cx, speed)
    delta = _math.emit_axis_angle_to_quat(cx, spin, op('mul', rate, dt))
    advanced = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, previous))
    advanced = _choose(cx, op('le', rate, 0.), previous, advanced)
    reaches = cx.select(op('add', limited, braking), op('fill', arrives, 0.), arrives)
    target = _choose(cx, reaches, _align(cx, goal, advanced), advanced)
    return _choose(cx, reset, current, _align(cx, target, previous)), speed


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    column = cx.temp(3, 1)
    for axis in range(3):
        if diagonal is not None:
            entry = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', entry, entry, diagonal.cols(axis))
        cx.issue('copy', column.rows(axis, 1), rhs.cols(axis))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, column)
    result = _math._join(cx, *(column.rows(axis, 1) for axis in range(3)))
    _math._release(cx, matrix, column, inverse, failed)
    return result


def emit(cx, model, constants):
    """Emit into a resident Context; lower with _chol.execute_ops."""
    field, op = cx.fields, cx.binary
    resident = set(range(len(cx.shapes))) - cx.free
    current = _unit(cx, field['qpos'])
    target, speed = _reference(cx, current)
    inverse = _math.emit_quat_inv(cx, current)
    axis, angle = _arc(cx, _math.emit_quat_mul(cx, inverse, target))
    error = _math._scale(cx, angle, axis)
    local = _math.emit_rotate(cx, speed, inverse)
    dt, velocity, valid, load = (field[name] for name in ('timestep', 'qvel', 'enabled', 'qfrc_applied'))
    kp, kd = (cx.select(valid, field[name], 0.) for name in ('kp', 'kd'))
    position = op('sub', error, _math._scale(cx, dt, velocity))
    free = op('add', op('mul', kp, position), op('mul', kd, op('sub', local, velocity)))
    diagonal = _math._scale(cx, dt, op('add', kd, _math._scale(cx, dt, kp)))
    implicit = _solve(cx, op('add', free, load), diagonal)
    raw = op('sub', free, op('mul', diagonal, implicit))
    lower, upper = field['force_min'], field['force_max']
    clipped = cx.select(op('greater', lower, raw), lower, raw)
    torque = cx.select(valid, cx.select(op('greater', clipped, upper), upper, clipped), 0.)
    actual = _solve(cx, op('add', torque, load))
    outputs = (target, speed, error, raw, torque, actual, valid, target, speed)
    for name, value in zip(BINDING.writes, outputs, strict=True):
        cx.issue('copy', field[name], value)
    for slot in set(range(len(cx.shapes))) - resident - cx.free:
        cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))


def build(m=None, G=1) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        shape = _shape(name)
        cx.fields[name] = cx.temp(*shape) if len(shape) == 2 else cx.temp(1, *shape)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    dtypes = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    valid_slot = cx.fields['valid'].slot

    @nki.jit
    def kernel(inertia, qpos, qvel, command, previous_qpos, previous_qvel, kp, kd, timestep,
               velocity_max, acceleration_max, reset, force_min, force_max, enabled, qfrc_applied):
        inputs = (inertia, qpos, qvel, command, previous_qpos, previous_qvel, kp, kd, timestep,
                  velocity_max, acceleration_max, reset, force_min, force_max, enabled, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == valid_slot else nl.float32
            output = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], dtypes)
