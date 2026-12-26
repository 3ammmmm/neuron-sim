"""Observe scalar joint limits without applying constraint or drive feedback."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Data, JointType, Model


class JointMargins(NamedTuple):
    valid: np.ndarray
    margin: np.ndarray
    approach_speed: np.ndarray
    predicted_qpos: np.ndarray
    predicted_violation: np.ndarray


def _ids(values, size):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(values, np.ndarray))):
        raise ValueError('expected a one-dimensional integer selection')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean IDs are not allowed')
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError('selection outside available IDs')
    return ids.astype(np.intp, copy=False)


def run(model: Model, data: Data, horizon, *, env_ids=None, joint_ids=None) -> JointMargins:
    """Select environments and hinge/slide joints in request order, retaining repeats.

    Horizon is a nonnegative (nenv,) array in state precision, indexed before
    selection. Defaults select every environment and every scalar joint.
    Predicted positions have shape (E, J); other outputs append (lower, upper).
    Positive speed closes a margin. Disabled or unbounded sides have infinite
    margin, zero speed and no violation. Landing on a bound is not a violation.
    """
    horizon = np.asarray(horizon)
    if model.dtype != data.dtype or horizon.dtype != data.dtype or horizon.shape != (data.nenv,):
        raise ValueError('expected matching precision and one horizon per environment')
    if data.qpos.shape != (data.nenv, model.nq) or data.qvel.shape != (data.nenv, model.nv):
        raise ValueError('state dimensions do not match model')
    scalar = (model.jnt_type == JointType.HINGE) | (model.jnt_type == JointType.SLIDE)
    joints = np.flatnonzero(scalar) if joint_ids is None else _ids(joint_ids, model.njnt)
    if not scalar[joints].all():
        raise ValueError('only hinge and slide joints have scalar margins')
    envs = np.arange(data.nenv) if env_ids is None else _ids(env_ids, data.nenv)
    duration = horizon[envs, None]
    if not np.isfinite(duration).all() or np.any(duration < 0):
        raise ValueError('prediction horizons must be finite and nonnegative')

    qpos = data.qpos[envs[:, None], model.jnt_qposadr[joints]]
    qvel = data.qvel[envs[:, None], model.jnt_dofadr[joints]]
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
        raise ValueError('selected joint state must be finite')
    limits = model.jnt_range[joints]
    limits[~model.jnt_limited[joints].astype(bool)] = (-np.inf, np.inf)
    lower, upper = limits.T
    if np.any(~(lower <= upper)) or np.isposinf(lower).any() or np.isneginf(upper).any():
        raise ValueError('invalid joint range')
    predicted = qpos + duration * qvel
    margin = np.stack((qpos - lower, upper - qpos), axis=-1)
    valid = np.broadcast_to(np.isfinite(limits), margin.shape).copy()
    speed = np.where(valid, np.stack((-qvel, qvel), axis=-1), 0)
    violation = np.stack((predicted < lower, predicted > upper), axis=-1)
    return JointMargins(valid, margin, speed, predicted, violation)
