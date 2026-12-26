"""Binds the current body motion to imu_specific_force: ideal accelerometer and gyro readings at mounted IMUs."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import view_material_points as material_points


def _slots(active, nenv, nsensor):
    """The caller's ``active`` as a boolean ``(nenv, nsensor)`` mask, or None when it is malformed."""
    if active is None:
        return np.ones((nenv, nsensor), np.bool_)
    mask = np.asarray(active)
    if mask.dtype != np.bool_ or mask.shape not in ((nsensor,), (nenv, nsensor)):
        return None
    return np.broadcast_to(mask, (nenv, nsensor))


def _mount_quat(mount_quat, dtype, active):
    """``mount_quat`` in ``dtype``, scaled to unit length where it is not unit to working precision; a zero or
    non-finite active one is refused."""
    quat = np.asarray(mount_quat)
    if quat.ndim < 1 or quat.shape[-1] != 4 or quat.dtype.kind not in 'iuf':
        return np.asarray(mount_quat, dtype)
    quat = quat.astype(np.float64)
    norm = np.linalg.norm(quat, axis=-1)
    bad = ~np.isfinite(norm) | (norm == 0)
    if bad.any():
        try:
            refused = bool((np.broadcast_to(bad, active.shape) & active).any()) if active is not None else True
        except ValueError:
            refused = True
        if refused:
            from neuron_sim.errors import InvalidArgumentError
            raise InvalidArgumentError('imu_specific_force: mount_quat must be finite and nonzero for every '
                                       'active IMU; it is scaled to unit length')
    # Only a quaternion outside the operator's unit tolerance is rescaled, so a unit one reads bit for bit
    # as before.
    scale = ~bad & (np.abs(norm - 1) > 16 * np.finfo(dtype).eps)
    unit = np.divide(quat, norm[..., None], out=quat.copy(), where=scale[..., None])
    return unit.astype(dtype)


def _finite(xquat, linear_acc, angular_vel, angular_acc, body_ids):
    """``(nenv, nsensor)``: True where the body state the IMU in that slot reads is all finite."""
    ids = np.asarray(body_ids)
    nenv, nbody = xquat.shape[:2]
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        return None
    known = (ids >= 0) & (ids < nbody)
    bodies = np.where(known, ids, 0).astype(np.intp)
    state = np.concatenate((xquat, linear_acc, angular_vel, angular_acc), axis=-1)
    finite = np.isfinite(state).all(axis=-1)
    return finite[:, bodies] | ~known[None, :] if nbody else np.ones((nenv, len(ids)), np.bool_)


def run(sim, xquat, cvel, cacc, device, *, body_ids, mount_pos, mount_quat, active=None, env_ids=None,
        sensor_ids=None):
    """Read IMUs mounted at ``mount_pos``, ``mount_quat`` (body frame) on bodies ``body_ids`` in the current state.

    The motion of each body origin comes from the step's ``cvel`` and ``cacc``: the linear acceleration
    from ``view_material_points`` at the origin, plus gravity (``cacc`` carries minus gravity, the
    accelerometer convention), the angular velocity and acceleration from the angular halves of ``cvel``
    (zero for bodies welded to the world) and ``cacc``. Gravity is the model's. ``active``,
    ``env_ids`` and ``sensor_ids`` are those of the operator. Returns ``(point_acc, specific_force,
    gyro, angular_acc)``; nothing is written.

    ``mount_quat`` (wxyz, ``(S, 4)`` or ``(E, S, 4)``) is scaled to unit length first, so a quaternion
    typed to a few digits is accepted; a zero or non-finite one on an active slot raises
    InvalidArgumentError. An active slot whose body state (orientation, accelerations or angular velocity)
    is not all finite in an environment, because that environment's state blew up, reads NaN in all four
    outputs; the other environments are read as usual. Inactive slots read zero.
    """
    linear_acc, angular_acc = material_points.origin_accelerations(sim, device, 'imu_specific_force', cacc)
    model = material_points.model(sim)
    nenv, dtype = len(xquat), xquat.dtype
    gravity = np.broadcast_to(np.asarray(model.opt.gravity, dtype), (nenv, 3))
    moving = model.body_dofnum[model.body_weldid] != 0
    angular_vel = np.ascontiguousarray(np.where(moving[None, :, None], cvel[..., :3], 0), dtype=dtype)
    nsensor = np.size(body_ids)
    wanted = _slots(active, nenv, nsensor)
    mount_quat = _mount_quat(mount_quat, dtype, wanted)
    finite = None if wanted is None else _finite(xquat, linear_acc, angular_vel, angular_acc, body_ids)
    blown = None if finite is None else wanted & ~finite
    if blown is not None and blown.any():
        # Leave the blown-up slots out of the operator so one environment does not stop the batch.
        active = wanted & finite
    result = ops.run('imu_specific_force', xquat, linear_acc, angular_vel, angular_acc, np.asarray(body_ids),
                     np.asarray(mount_pos, dtype), mount_quat, np.ascontiguousarray(gravity),
                     active=active, env_ids=env_ids, sensor_ids=sensor_ids, device=device)
    if blown is None or not blown.any():
        return result
    rows = np.arange(nenv) if env_ids is None else np.asarray(env_ids, np.intp)
    slots = np.arange(nsensor) if sensor_ids is None else np.asarray(sensor_ids, np.intp)
    hole = blown[np.ix_(rows, slots)][..., None]
    return tuple(np.where(hole, np.nan, np.asarray(value)).astype(np.asarray(value).dtype) for value in result)
