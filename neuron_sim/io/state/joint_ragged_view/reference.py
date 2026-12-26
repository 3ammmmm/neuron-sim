"""Compact joint snapshots indexed by ordered (environment, joint) pairs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Data, JointType, Model


class JointRaggedView(NamedTuple):
    env_ids: np.ndarray
    joint_ids: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    qpos_valid: np.ndarray
    qvel_valid: np.ndarray
    qpos_adr: np.ndarray
    qvel_adr: np.ndarray


def _ids(values, limit):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(values, np.ndarray))):
        raise ValueError('expected a one-dimensional integer sequence')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean IDs are not allowed')
    if np.any(ids < 0) or np.any(ids >= limit):
        raise IndexError('ID out of range')
    return ids.astype(np.intp)


def _addresses(starts, widths, size):
    if np.any(starts < 0) or np.any(starts >= size):
        raise ValueError('invalid joint start address')
    starts = starts.astype(np.intp, copy=False)
    if np.any(widths > size - starts):
        raise ValueError('joint extends beyond state')
    offsets = np.arange(widths.max(initial=0))
    return np.where(offsets < widths[:, None], starts[:, None] + offsets, -1)


def _layout(model, data, env_ids, joint_ids):
    rows = _ids(env_ids, data.nenv)
    joints = _ids(joint_ids, model.njnt)
    if rows.shape != joints.shape:
        raise ValueError('one joint ID required per environment ID')
    for array in (model.jnt_type, model.jnt_qposadr, model.jnt_dofadr):
        if array.shape != (model.njnt,) or array.dtype.kind not in 'iu':
            raise ValueError('expected integer joint tables of length njnt')
    for state, size in ((data.qpos, model.nq), (data.qvel, model.nv)):
        if state.shape != (data.nenv, size) or state.dtype != data.dtype:
            raise ValueError('state shape or precision mismatch')
    kinds = model.jnt_type[joints]
    if np.any(kinds < 0) or np.any(kinds >= len(JointType)):
        raise ValueError('invalid joint type')
    pos_width = np.where(kinds == JointType.FREE, 7, np.where(kinds == JointType.BALL, 4, 1))
    vel_width = np.where(kinds == JointType.FREE, 6, np.where(kinds == JointType.BALL, 3, 1))
    pos = _addresses(model.jnt_qposadr[joints], pos_width, model.nq)
    vel = _addresses(model.jnt_dofadr[joints], vel_width, model.nv)
    return rows, joints, pos, vel


def _gather(state, rows, addresses):
    valid = addresses >= 0
    values = np.zeros(addresses.shape, dtype=state.dtype)
    requests, components = np.nonzero(valid)
    values[valid] = state[rows[requests], addresses[requests, components]]
    return values, valid


def joint_ragged_view(model: Model, data: Data, env_ids, joint_ids) -> JointRaggedView:
    """Gather paired IDs in order, including repeats, without aliasing Data.

    Each field has its own maximum selected width (zero for no requests).
    Padding has value 0, validity False and column -1. Together with env_ids
    each valid column identifies a scalar in the original state.
    """
    rows, joints, pos, vel = _layout(model, data, env_ids, joint_ids)
    qpos, pos_valid = _gather(data.qpos, rows, pos)
    qvel, vel_valid = _gather(data.qvel, rows, vel)
    return JointRaggedView(rows, joints, qpos, qvel, pos_valid, vel_valid, pos, vel)


def _plan(state, rows, expected, values, valid, addresses, mask):
    if values.shape != expected.shape or values.dtype != state.dtype:
        raise ValueError('snapshot shape or precision mismatch')
    if addresses.dtype.kind not in 'iu' or not np.array_equal(addresses, expected):
        raise ValueError('snapshot address mismatch')
    if valid.dtype != bool or not np.array_equal(valid, expected >= 0):
        raise ValueError('snapshot validity mismatch')
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape not in ((), rows.shape, expected.shape):
        raise ValueError('expected a boolean field, row or component mask')
    selected = valid & (mask[:, None] if mask.ndim == 1 else mask)
    requests, components = np.nonzero(selected)
    targets = rows[requests], expected[requests, components]
    flat = np.ravel_multi_index(targets, state.shape)
    if np.unique(flat).size != flat.size:
        raise ValueError('conflicting joint writes')
    return targets, values[selected]


def restore_joint_ragged_view(model: Model, data: Data, view: JointRaggedView, *,
                              qpos_mask=True, qvel_mask=True) -> Data:
    """Restore into new state arrays after validating both write sets.

    Each boolean mask selects a whole field, request rows (K,) or individual
    components (K, width). Padding never writes. Repeated active destinations
    within either field are errors, even when their values agree.
    """
    rows, _, pos, vel = _layout(model, data, view.env_ids, view.joint_ids)
    pos_ids, pos_values = _plan(data.qpos, rows, pos, view.qpos, view.qpos_valid, view.qpos_adr, qpos_mask)
    vel_ids, vel_values = _plan(data.qvel, rows, vel, view.qvel, view.qvel_valid, view.qvel_adr, qvel_mask)
    qpos, qvel = data.qpos.copy(), data.qvel.copy()
    qpos[pos_ids] = pos_values
    qvel[vel_ids] = vel_values
    return data.replace(qpos=qpos, qvel=qvel)
