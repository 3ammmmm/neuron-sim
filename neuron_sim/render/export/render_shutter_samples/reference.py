"""Sample rigid instance trajectories over per-camera shutter intervals."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.render.export.render_pose_sample.reference import PoseFrame, _slerp, _validate


class ShutterSamples(NamedTuple):
    time: np.ndarray
    instance_id: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    world: np.ndarray
    valid: np.ndarray
    history_valid: np.ndarray


def _usable(frame):
    return ((frame.instance_id >= 0) & np.isfinite(frame.xpos).all(axis=-1)
            & np.isfinite(frame.xquat).all(axis=-1) & (frame.xquat != 0).any(axis=-1))


def render_shutter_samples(current: PoseFrame, previous: PoseFrame, shutter_open, shutter_close,
                           fractions, reset=False) -> ShutterSamples:
    """Sample absolute shutter times in current instance order, before culling.

    Open and close broadcast to (E,C); scalars denote one camera. Fractions
    are a shared nonempty (S,) vector in [0,1]. Return requested float64 time
    (E,C,S), current IDs and history_valid (E,I), and poses and valid with
    leading axes (E,C,S,I). World maps local column vectors to world space.

    Clamp each pose query to the two commits. Interpolate position linearly
    and unit wxyz rotations along the shortest arc, with the half-turn rule
    of render_pose_sample. Hold current on birth, reset, non-increasing time
    or unusable history. Removed IDs disappear. Padding, nonfinite current
    poses and zero quaternions yield zero data and false validity.
    """
    nenv, nslot = current.instance_id.shape
    dtype = current.xpos.dtype
    for frame in (current, previous):
        _validate(frame, nenv, dtype)
    start, stop = (np.broadcast_to(np.asarray(frame.time, np.float64), (nenv,))
                   for frame in (previous, current))
    opened, closed, _ = np.broadcast_arrays(np.asarray(shutter_open, np.float64),
                                            np.asarray(shutter_close, np.float64), start[:, None])
    fractions = np.asarray(fractions, np.float64)
    if opened.ndim != 2 or opened.shape[0] != nenv or np.any(closed < opened):
        raise ValueError('expected ordered shutter intervals (E,C)')
    if fractions.ndim != 1 or not fractions.size or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError('expected sample fractions (S,) in [0,1]')
    if not all(np.isfinite(value).all() for value in (start, stop, opened, closed, fractions)):
        raise ValueError('expected finite times and fractions')
    time = opened[..., None] + (closed - opened)[..., None] * fractions
    time[..., fractions == 1] = closed[..., None]
    continuous = (stop > start) & ~np.broadcast_to(np.asarray(reset, bool), (nenv,))
    elapsed = np.clip(time, start[:, None, None], stop[:, None, None]) - start[:, None, None]
    weight = np.ones_like(time)
    np.divide(elapsed, (stop - start)[:, None, None], out=weight, where=continuous[:, None, None])

    active = _usable(current)
    usable = _usable(previous)
    slots = np.full(active.shape, -1, np.intp)
    for env in np.flatnonzero(continuous):
        lookup = {previous.instance_id[env, slot]: slot for slot in np.flatnonzero(usable[env])}
        for slot in np.flatnonzero(active[env]):
            slots[env, slot] = lookup.get(current.instance_id[env, slot], -1)
    history = slots >= 0
    shape = (*time.shape, nslot)
    valid = np.broadcast_to(active[:, None, None], shape).copy()
    pos = np.zeros((*shape, 3), dtype)
    quat = np.zeros((*shape, 4), dtype)
    env, slot = np.nonzero(active)
    pos[env, :, :, slot] = current.xpos[env, slot, None, None]
    quat[env, :, :, slot] = _math.normalize(current.xquat[env, slot])[:, None, None]

    env, camera, sample, slot = indices = np.nonzero(history[:, None, None] & (weight[..., None] < 1))
    source = slots[env, slot]
    blend = weight[env, camera, sample, None].astype(dtype)
    old_pos = previous.xpos[env, source]
    old_quat = _math.normalize(previous.xquat[env, source])
    pos[indices] = (1 - blend) * old_pos + blend * pos[indices]
    quat[indices] = np.where(blend == 0, old_quat, _slerp(old_quat, quat[indices], blend))

    world = np.zeros((*shape, 4, 4), dtype)
    world[..., :3, :3] = _math.quat_to_mat(quat)
    world[..., :3, 3] = pos
    world[..., 3, 3] = valid
    return ShutterSamples(time, current.instance_id.copy(), pos, quat, world, valid, history)
