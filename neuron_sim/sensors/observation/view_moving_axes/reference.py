"""Signed motion along directions attached to reference body frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import rotate
from neuron_sim.types import Data, Model


class MovingAxes(NamedTuple):
    world_axis: np.ndarray
    projection: np.ndarray
    projection_rate: np.ndarray
    angular_speed: np.ndarray
    valid: np.ndarray


def _body_ids(ids, shape):
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError("body IDs must be integers")
    if ids.shape == shape[:1] and len(shape) == 2:
        ids = ids[:, None]
    return np.broadcast_to(ids, shape)


def _motion(model, data, env, body):
    position = data.xpos[env, body]
    moving = model.body_dofnum[model.body_weldid[body]] != 0
    velocity = np.where(moving[:, None], data.cvel[env, body], 0)
    angular = velocity[:, :3]
    offset = position - data.subtree_com[env, model.body_rootid[body]]
    return position, angular, velocity[:, 3:] + np.cross(angular, offset)


def view_moving_axes(model: Model, data: Data, ref_body, obs_body, local_axis) -> MovingAxes:
    """Project observed minus reference XBODY motion onto unit reference axes.

    Axes have shape (nenv, 3) or (nenv, ntask, 3). Integer IDs may be
    scalar, per environment, or per task in each environment. Outputs keep
    the leading axes. Body 0 is world. Out-of-range IDs and zero/nonfinite
    axes produce valid=False and all zeros, without gathering those slots.
    """
    axis = np.asarray(local_axis, dtype=data.dtype)
    if axis.ndim not in (2, 3) or axis.shape[0] != data.nenv or axis.shape[-1] != 3:
        raise ValueError("local_axis must have shape (nenv, [ntask,] 3)")
    shape = axis.shape[:-1]
    ref = _body_ids(ref_body, shape)
    obs = _body_ids(obs_body, shape)
    scale = np.max(np.abs(axis), axis=-1)
    valid = (np.isfinite(scale) & (scale > 0) & (ref >= 0) & (ref < model.nbody)
             & (obs >= 0) & (obs < model.nbody))
    env = np.nonzero(valid)[0]
    unit = axis[valid] / scale[valid, None]
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    direction = rotate(unit, data.xquat[env, ref[valid]])
    ref_pos, ref_ang, ref_vel = _motion(model, data, env, ref[valid])
    obs_pos, obs_ang, obs_vel = _motion(model, data, env, obs[valid])
    delta = obs_pos - ref_pos
    axis_rate = np.cross(ref_ang, direction)

    world_axis = np.zeros_like(axis)
    world_axis[valid] = direction
    projection = np.zeros(shape, dtype=data.dtype)
    rate = np.zeros_like(projection)
    speed = np.zeros_like(projection)
    projection[valid] = np.sum(delta * direction, axis=-1)
    rate[valid] = np.sum((obs_vel - ref_vel) * direction + delta * axis_rate, axis=-1)
    speed[valid] = np.sum((obs_ang - ref_ang) * direction, axis=-1)
    return MovingAxes(world_axis, projection, rate, speed, valid)
