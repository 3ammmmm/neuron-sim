"""Indexed free-joint resets in the reference body's local frame."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream


def _columns(addresses, size, width, njoint):
    starts = np.asarray(addresses)
    if starts.shape != (njoint,) or starts.dtype.kind not in 'iu':
        raise ValueError('expected one integer address per free joint')
    if size < width or np.any(starts < 0) or np.any(starts > size - width):
        raise ValueError('free joint outside state')
    columns = starts.astype(np.intp)[:, None] + np.arange(width)
    if np.unique(columns).size != columns.size:
        raise ValueError('overlapping free joints')
    return columns


def free_body_randomization(qpos, qvel, *, qpos0, qvel0, jnt_qposadr, jnt_dofadr, joint_ids,
                            seed, env_ids, episodes, counts, ranges=None, enabled=None, reset_ids=None, restore=False):
    """Return copied qpos, qvel, next_counts and a boolean (E,) commit mask.

    States are (E,nq), (E,nv); shared baselines omit E. Supply J free-joint
    starts in each state and unique stable uint32 joint and environment IDs.
    reset_ids indexes rows (None: all, repeats commit once). Each selected
    (environment, joint) advances its (E,J) uint64 count by 12 via env_random_stream,
    using joint ID as channel and episodes (E,) as episode numbers.

    ranges (J,4,3,2) holds local xyz intervals for translation, rotation
    vector (radians), linear and angular velocity. Optional boolean enabled
    (J,4,3) zeros individual offsets without shifting sample addresses.
    Real arrays share float32 or float64. qpos stores world position and
    wxyz orientation; qvel stores world linear and new-body angular velocity.
    Restore writes the baseline (orientation normalized) without sampling.
    """
    if qpos.ndim != 2 or qpos.dtype not in (np.float32, np.float64):
        raise ValueError('expected floating (E,nq) qpos')
    nenv, nq = qpos.shape
    if qvel.ndim != 2 or qvel.shape[0] != nenv or qvel.dtype != qpos.dtype:
        raise ValueError('expected matching (E,nv) qvel')
    if any(base.shape != state.shape[1:] or base.dtype != qpos.dtype
           for base, state in ((qpos0, qpos), (qvel0, qvel))):
        raise ValueError('baseline must match state layout and precision')
    joint_ids, env_ids, counts = map(np.asarray, (joint_ids, env_ids, counts))
    njoint = joint_ids.size
    if not njoint or joint_ids.shape != (njoint,) or env_ids.shape != (nenv,):
        raise ValueError('expected environment and free-joint ID vectors')
    if np.unique(joint_ids).size != njoint or np.unique(env_ids).size != nenv:
        raise ValueError('IDs must be unique')
    if counts.shape != (nenv, njoint) or counts.dtype != np.uint64:
        raise ValueError('expected uint64 counts of shape (E,J)')
    if not isinstance(restore, (bool, np.bool_)):
        raise ValueError('restore must be boolean')
    rows = np.arange(nenv) if reset_ids is None else np.asarray(reset_ids)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be an integer vector')
    if np.any(rows < 0) or np.any(rows >= nenv):
        raise IndexError('reset row out of range')
    selected = np.zeros(nenv, bool)
    selected[rows.astype(np.intp)] = True
    pos_cols = _columns(jnt_qposadr, nq, 7, njoint)
    vel_cols = _columns(jnt_dofadr, qvel.shape[1], 6, njoint)
    pose, velocity = qpos0[pos_cols], qvel0[vel_cols]
    scale = np.max(np.abs(pose[:, 3:]), axis=-1, keepdims=True)
    if not np.isfinite(pose).all() or not np.isfinite(velocity).all() or np.any(scale == 0):
        raise ValueError('invalid free-joint baseline')
    quat = _math.normalize(pose[:, 3:] / scale)
    pose[:, 3:] = quat
    next_counts = counts.copy()
    if not restore:
        shape = (njoint, 4, 3)
        if ranges is None or ranges.shape != (*shape, 2) or ranges.dtype != qpos.dtype:
            raise ValueError('expected matching (J,4,3,2) ranges')
        low, high = ranges[..., 0], ranges[..., 1]
        if not np.isfinite(ranges).all() or np.any(low > high):
            raise ValueError('expected finite ordered ranges')
        if enabled is not None and (enabled.shape != shape or enabled.dtype != bool):
            raise ValueError('expected boolean (J,4,3) enabled')
        unit = np.empty((selected.sum(), *shape), dtype=qpos.dtype)
        for index, channel in enumerate(joint_ids):
            _, samples, next_counts[:, index] = env_random_stream(
                seed, env_ids, episodes, channel, counts[:, index], size=12, selected=selected, dtype=qpos.dtype)
            unit[:, index] = samples[selected].reshape(-1, 4, 3)
        with np.errstate(over='ignore', invalid='ignore'):
            offsets = np.clip((1 - unit) * low + unit * high, low, high)
            if enabled is not None:
                offsets[:, ~enabled] = 0
            translation, rotation, linear, angular = np.moveaxis(offsets, 2, 0)
            axis, angle = _math.normalize_with_norm(rotation)
            delta = _math.axis_angle_to_quat(axis, angle)
            orientation = _math.normalize(_math.quat_mul(quat, delta))
            orientation = np.where((angle == 0)[..., None], quat, orientation)
            position = pose[:, :3] + _math.rotate(translation, quat)
            world = velocity[:, :3] + _math.rotate(linear, quat)
            local = _math.rotate(velocity[:, 3:] + angular, _math.quat_inv(delta))
            pose = np.concatenate((position, orientation), axis=-1)
            velocity = np.concatenate((world, local), axis=-1)
        if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
            raise ValueError('nonfinite randomized state')
    new_pos, new_vel = qpos.copy(), qvel.copy()
    target = np.flatnonzero(selected)[:, None, None]
    new_pos[target, pos_cols] = pose
    new_vel[target, vel_cols] = velocity
    return new_pos, new_vel, next_counts, selected
