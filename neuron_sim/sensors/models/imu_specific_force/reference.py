"""Instantaneous readings at rigidly mounted IMUs."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import quat_to_mat


def _ids(values, size, name):
    if values is None:
        return np.arange(size)
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError(f'{name} must be a one-dimensional integer sequence')
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError(f'{name} out of range')
    return ids.astype(np.intp, copy=False)


def imu_specific_force(xquat, linear_acc, angular_vel, angular_acc, body_ids,
                       mount_pos, mount_quat, gravity, *, active=None, env_ids=None, sensor_ids=None):
    """Return point acceleration (world), specific force, gyro and angular acceleration (sensor).

    Body inputs (E,B,4/3) are body-to-world wxyz and world vectors. linear_acc
    is the physical acceleration of the body origin, not gravity-adjusted cacc.
    gravity is (E,3). body_ids (S,) maps slots to bodies. Sensor-to-body poses
    and boolean active accept (S,...) or (E,S,...), with wxyz orientations.
    Each (selected E, selected S, 3) output preserves order and duplicates.
    Inactive slots yield zeros and need no valid body or pose.
    """
    xquat, body_ids = np.asarray(xquat), np.asarray(body_ids)
    dtype = xquat.dtype
    if xquat.ndim != 3 or xquat.shape[-1] != 4 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 xquat (E,B,4)')
    if body_ids.ndim != 1 or body_ids.dtype.kind not in 'iu':
        raise ValueError('expected integer body_ids (S,)')
    nenv, nbody = xquat.shape[:2]
    nsensor = len(body_ids)

    def field(value, shape, name, shared=False, expected=dtype):
        array = np.asarray(value)
        if shared and array.shape == shape[1:]:
            array = np.broadcast_to(array, shape)
        if array.shape != shape or array.dtype != expected:
            raise ValueError(f'expected {name} with shape {shape} and dtype {expected}')
        return array

    linear_acc = field(linear_acc, (nenv, nbody, 3), 'linear_acc')
    angular_vel = field(angular_vel, (nenv, nbody, 3), 'angular_vel')
    angular_acc = field(angular_acc, (nenv, nbody, 3), 'angular_acc')
    gravity = field(gravity, (nenv, 3), 'gravity')
    mount_pos = field(mount_pos, (nenv, nsensor, 3), 'mount_pos', shared=True)
    mount_quat = field(mount_quat, (nenv, nsensor, 4), 'mount_quat', shared=True)
    if active is None:
        active = np.ones(nsensor, bool)
    active = field(active, (nenv, nsensor), 'active', shared=True, expected=bool)
    rows = _ids(env_ids, nenv, 'env_ids')
    slots = _ids(sensor_ids, nsensor, 'sensor_ids')
    mask = active[np.ix_(rows, slots)]
    row, col = np.nonzero(mask)
    env, sensor = rows[row], slots[col]
    body = body_ids[sensor]
    if np.any(body < 0) or np.any(body >= nbody):
        raise IndexError('active body_ids out of range')

    orientation, mount = xquat[env, body], mount_quat[env, sensor]
    offset, grav = mount_pos[env, sensor], gravity[env]
    origin, omega, alpha = linear_acc[env, body], angular_vel[env, body], angular_acc[env, body]
    if not all(np.isfinite(value).all() for value in (orientation, mount, offset, grav, origin, omega, alpha)):
        raise ValueError('nonfinite active IMU input')
    for quat in (orientation, mount):
        if np.any(np.abs(np.linalg.norm(quat, axis=-1) - 1) > 16 * np.finfo(dtype).eps):
            raise ValueError('expected unit quaternions')

    rotation = quat_to_mat(orientation)
    arm = np.einsum('nij,nj->ni', rotation, offset)
    point = origin + np.cross(alpha, arm) + np.cross(omega, np.cross(omega, arm))
    sensor_to_world = rotation @ quat_to_mat(mount)
    local = np.stack((point - grav, omega, alpha), axis=1) @ sensor_to_world
    result = np.zeros((*mask.shape, 4, 3), dtype=dtype)
    result[mask, 0, :] = point
    result[mask, 1:, :] = local
    return tuple(result[:, :, index] for index in range(4))
