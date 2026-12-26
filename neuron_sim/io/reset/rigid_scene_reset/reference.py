"""Rigid scene reset for MuJoCo free roots."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import JointType


def _indices(ids, size):
    if isinstance(ids, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in ids):
        raise ValueError('boolean IDs are invalid')
    values = np.asarray(ids)
    if values.ndim != 1 or (values.size and values.dtype.kind not in 'iu'):
        raise ValueError('expected an integer ID vector')
    if np.any(values < 0) or np.any(values >= size):
        raise IndexError('ID outside model or batch')
    return np.unique(values.astype(np.intp))


def _unit(quat):
    scale = np.max(np.abs(quat), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError('zero quaternion')
    return _math.normalize(quat / scale)


def rigid_scene_reset(model, qpos, qvel, *, rotation, translation, pivot=None, linear=None, angular=None,
                      env_ids=None, body_ids=None):
    """Return copied qpos, qvel and an (E,) mask of environments with updated roots.

    Select all environments and free bodies by default. Repeated IDs are
    idempotent; explicitly selecting a fixed or non-root body is invalid.
    World vectors and wxyz rotation are shared (D,) or per environment (E,D),
    in state precision. Finite nonzero quaternions are normalized. Optional
    vectors default to zero. Linear is the added velocity at pivot+translation;
    angular is the added world spin. Free-joint angular qvel stays body-local.
    """
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or qpos.dtype not in (np.float32, np.float64):
        raise ValueError('expected floating (E,nq) qpos')
    nenv = len(qpos)
    if qvel.shape != (nenv, model.nv) or qvel.dtype != qpos.dtype:
        raise ValueError('expected matching (E,nv) qvel')
    rows = np.arange(nenv) if env_ids is None else _indices(env_ids, nenv)
    joints = np.flatnonzero(model.jnt_type == JointType.FREE)
    if body_ids is not None:
        bodies = _indices(body_ids, model.nbody)
        joints = joints[np.isin(model.jnt_bodyid[joints], bodies)]
        if joints.size != bodies.size:
            raise ValueError('only free root bodies can be reset')
    committed = np.zeros(nenv, dtype=bool)
    if joints.size:
        committed[rows] = True
    target = np.flatnonzero(committed)[:, None, None]

    def field(value, width=3):
        value = np.asarray(value)
        if value.shape not in ((width,), (nenv, width)) or value.dtype != qpos.dtype:
            raise ValueError('transform shape or precision mismatch')
        selected = np.broadcast_to(value, (nenv, width))[committed, None, :]
        if not np.isfinite(selected).all():
            raise ValueError('nonfinite transform')
        return selected

    delta = _unit(field(rotation, 4))
    shift = field(translation)
    center, drift, spin = (field(value) if value is not None else np.zeros(3, dtype=qpos.dtype)
                           for value in (pivot, linear, angular))
    pos_cols = model.jnt_qposadr[joints, None] + np.arange(7)
    vel_cols = model.jnt_dofadr[joints, None] + np.arange(6)
    pose, velocity = qpos[target, pos_cols], qvel[target, vel_cols]
    if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
        raise ValueError('nonfinite free root state')
    orientation = _math.normalize(_math.quat_mul(delta, _unit(pose[..., 3:])))
    with np.errstate(over='ignore', invalid='ignore'):
        radius = _math.rotate(pose[..., :3] - center, delta)
        pose[..., :3] = center + shift + radius
        pose[..., 3:] = orientation
        velocity[..., :3] = _math.rotate(velocity[..., :3], delta) + drift + np.cross(spin, radius)
        velocity[..., 3:] += _math.rotate(spin, _math.quat_inv(orientation))
    if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
        raise ValueError('nonfinite transformed state')
    new_pos, new_vel = qpos.copy(), qvel.copy()
    new_pos[target, pos_cols] = pose
    new_vel[target, vel_cols] = velocity
    return new_pos, new_vel, committed
