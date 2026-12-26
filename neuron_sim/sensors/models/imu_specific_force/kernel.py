"""Standalone batched IMU readings for runtime body and mount assignments."""

from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('imu_specific_force', ('motion', 'body_ids', 'mount', 'gravity', 'active'),
                  ('point_acc', 'specific_force', 'local_vel', 'local_acc'))


@dataclass(frozen=True)
class ImuData:
    motion: np.ndarray
    body_ids: np.ndarray
    mount: np.ndarray
    gravity: np.ndarray
    active: np.ndarray
    point_acc: np.ndarray
    specific_force: np.ndarray
    local_vel: np.ndarray
    local_acc: np.ndarray

    @property
    def dtype(self):
        return self.motion.dtype

    @property
    def nenv(self):
        return len(self.motion)

    def replace(self, **updates):
        return replace(self, **updates)


def _indices(selection, size, name):
    if selection is None:
        return np.arange(size)
    indices = np.asarray(selection)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in 'iu'):
        raise ValueError(f'expected integer vector for {name}')
    if (indices < 0).any() or (indices >= size).any():
        raise IndexError(f'{name} out of range')
    return indices.astype(np.int64, copy=False)


def prepare(xquat, linear_acc, angular_vel, angular_acc, body_ids, mount_pos, mount_quat, gravity,
            *, active=None, env_ids=None, sensor_ids=None):
    """Validate selected active inputs; keep all body rows for device-side gathering."""
    xquat, body_ids = np.asarray(xquat), np.asarray(body_ids)
    if xquat.ndim != 3 or xquat.shape[-1] != 4 or xquat.dtype != np.float32:
        raise ValueError('expected float32 xquat (E,B,4)')
    if body_ids.ndim != 1 or body_ids.dtype.kind not in 'iu':
        raise ValueError('expected integer body_ids (S,)')
    nenv, bodies = xquat.shape[:2]
    sensors = len(body_ids)
    rows = _indices(env_ids, nenv, 'env_ids')
    slots = _indices(sensor_ids, sensors, 'sensor_ids')

    def field(value, shape, name, shared=False, dtype=np.float32):
        array = np.asarray(value)
        if shared and array.shape == shape:
            array = np.broadcast_to(array, (nenv, *shape))
        if array.shape != (nenv, *shape) or array.dtype != dtype:
            raise ValueError(f'invalid shape or dtype for {name}')
        return array[rows[:, None], slots] if shared else array[rows]

    if active is None:
        active = np.ones(sensors, bool)
    active = field(active, (sensors,), 'active', True, bool)
    ids = np.broadcast_to(body_ids[slots], active.shape)
    env, sensor = np.nonzero(active)
    body = ids[env, sensor]
    if (body < 0).any() or (body >= bodies).any():
        raise IndexError('active body_ids out of range')
    motion = np.concatenate((xquat[rows], field(linear_acc, (bodies, 3), 'linear_acc'),
                             field(angular_vel, (bodies, 3), 'angular_vel'),
                             field(angular_acc, (bodies, 3), 'angular_acc')), axis=-1)
    mount = np.concatenate((field(mount_pos, (sensors, 3), 'mount_pos', True),
                            field(mount_quat, (sensors, 4), 'mount_quat', True)), axis=-1)
    gravity = field(gravity, (3,), 'gravity')
    used, poses = motion[env, body], mount[active]
    if not all(np.isfinite(array).all() for array in (used, poses, gravity[env])):
        raise ValueError('nonfinite active IMU input')
    for quat in (used[:, :4], poses[:, 3:]):
        if (abs((quat * quat).sum(axis=-1) ** .5 - 1) > 16 * np.finfo(np.float32).eps).any():
            raise ValueError('expected unit quaternions')
    if not bodies:
        motion = np.zeros((len(rows), 1, 13), np.float32)
    outputs = tuple(np.empty((*active.shape, 3), np.float32) for _ in BINDING.writes)
    return ImuData(motion, ids, mount, gravity, active, *outputs)


def _gather(cx, motion, ids):
    sensors = ids.shape[0]
    gathered = cx.temp(sensors, 13)
    mask = cx.temp(sensors, 13)
    for body in range(motion.shape[0]):
        if body:
            match = cx.binary('ge', ids, body)
            for col in range(13):
                cx.issue('copy', mask.cols(col), match)
            cx.release(match)
        for sensor in range(sensors):
            target = gathered.rows(sensor, 1)
            source = motion.rows(body, 1)
            if body:
                cx.issue('copy_if', target, source, mask.rows(sensor, 1))
            else:
                cx.issue('copy', target, source)
    cx.release(mask)
    return gathered


def emit(cx, model, constants):
    fields = cx.fields
    sensors = fields['active'].shape[0]
    mask = cx.temp(sensors, 13, nl.int32)
    for col in range(13):
        cx.issue('copy', mask.cols(col), fields['active'])
    gathered = _gather(cx, fields['motion'], fields['body_ids'])
    motion = cx.select(mask, gathered, 0.)
    cx.release(gathered)
    mount = cx.select(mask.cols(0, 7), fields['mount'], 0.)
    gravity = cx.temp(sensors, 3)
    cx.issue('fill', gravity, gravity, 0.)
    for sensor in range(sensors):
        cx.issue('copy_if', gravity.rows(sensor, 1), fields['gravity'], mask.rows(sensor, 1).cols(0, 3))
    cx.release(mask)

    rotation = _math.emit_quat_to_mat(cx, motion.cols(0, 4))
    arm = _math.emit_mat_vec(cx, rotation, mount.cols(0, 3))
    omega, alpha = motion.cols(7, 3), motion.cols(10, 3)
    tangent = _math.emit_cross(cx, alpha, arm)
    velocity = _math.emit_cross(cx, omega, arm)
    cx.release(arm)
    radial = _math.emit_cross(cx, omega, velocity)
    cx.release(velocity)
    point = cx.binary('add', motion.cols(4, 3), tangent)
    cx.issue('add', point, point, radial)
    cx.release(tangent)
    cx.release(radial)
    fields['point_acc'] = point
    force = cx.binary('sub', point, gravity)
    cx.release(gravity)
    local = _math.emit_quat_to_mat(cx, mount.cols(3, 4))
    frame = _math.emit_mat_mat(cx, rotation, local)
    for name, vector in zip(BINDING.writes[1:], (force, omega, alpha), strict=True):
        fields[name] = _math.emit_mat_t_vec(cx, frame, vector)
    for tile in (motion, mount, rotation, local, frame, force):
        cx.release(tile)


def build(m, G=1):
    """Build for a model or a standalone (selected sensor count, body count)."""
    if not isinstance(m, tuple):
        return m.cache((__name__, G), lambda: build((m.nsensor, m.nbody), G))
    sensors, bodies = m
    if sensors < 1 or bodies < 1:
        raise ValueError('expected nonempty sensor and body axes')
    cx = _conv.Context(G)
    shapes = ((bodies, 13), (sensors, 1), (sensors, 7), (1, 3), (sensors, 1))
    types = (np.float32, np.int32, np.float32, np.float32, np.int32)
    for name, shape, dtype in zip(BINDING.reads, shapes, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, m, ())
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    slots, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(motion, body_ids, mount, gravity, active):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(slots)]
        for num, arg in enumerate((motion, body_ids, mount, gravity, active)):
            nisa.dma_copy(dst=tiles[num], src=arg)
        _conv.execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(slots[num], nl.float32, buffer=nl.shared_hbm) for num in targets)
        for index, num in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=tiles[num])
        return outputs

    cx.instructions['DMA'] = len(types) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, slots[:len(types)], types)


def imu_specific_force(*args, **kwargs):
    """Run a float32 IMU view with the same selections and return order as the reference."""
    data = prepare(*args, **kwargs)
    if not data.active.size:
        return tuple(getattr(data, name) for name in BINDING.writes)
    result = build((data.active.shape[1], data.motion.shape[1])).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
