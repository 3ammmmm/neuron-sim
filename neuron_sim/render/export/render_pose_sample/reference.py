"""Camera-independent sampling of two committed rigid pose batches."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.render.export.render_instances import reference as render_instances


class PoseFrame(NamedTuple):
    time: np.ndarray | float
    instance_id: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


class PoseSample(NamedTuple):
    world: np.ndarray
    normal: np.ndarray
    instance_id: np.ndarray
    valid: np.ndarray
    history_valid: np.ndarray


def _validate(frame, nenv, dtype):
    ids = frame.instance_id
    if ids.ndim != 2 or ids.shape[0] != nenv or ids.dtype.kind not in 'iu' or np.any(ids < -1):
        raise ValueError('expected integer instance_id (E,I), -1 for empty slots')
    if frame.xpos.shape != (*ids.shape, 3) or frame.xquat.shape != (*ids.shape, 4):
        raise ValueError('expected per-instance xpos and xquat')
    if dtype not in (np.float32, np.float64) or frame.xpos.dtype != dtype or frame.xquat.dtype != dtype:
        raise ValueError('both frames must share float32 or float64 precision')
    for row in ids:
        active = row[row >= 0]
        if len(set(active)) != active.size:
            raise ValueError('duplicate active instance ID')


def _slerp(start, end, weight):
    dot = np.sum(start * end, axis=-1, keepdims=True)
    flip = dot < 0
    tied = dot[:, 0] == 0
    for quat in (start[tied], end[tied]):
        dominant = np.argmax(np.abs(quat), axis=-1)
        flip[tied, 0] ^= quat[np.arange(len(quat)), dominant] < 0
    end = np.where(flip, -end, end)
    angle = np.arccos(np.minimum(np.abs(dot), 1))
    left = np.sin((1 - weight) * angle)
    right = np.sin(weight * angle)
    return _math.normalize(np.where(angle == 0, 1 - weight, left) * start
                           + np.where(angle == 0, weight, right) * end)


def render_pose_sample(current: PoseFrame, previous: PoseFrame, display_time, local_pos, local_mat, scale,
                       reset=False) -> PoseSample:
    """Sample in current slot order, before per-camera culling.

    Frames contain IDs (E,I), body positions (E,I,3) and wxyz quaternions
    (E,I,4); capacities may differ. IDs are unique per environment except
    for -1 padding. Times and reset broadcast to (E,). Match by ID only
    across increasing, unreset commits. Clamp the display clock to this
    interval; otherwise hold current, including newly created instances.
    Removed IDs have no output. At a half turn choose representatives with
    positive largest-magnitude component (first in wxyz order for ties).

    Current local translation, rotation and signed scale broadcast to
    (E,I,3), (E,I,3,3), (E,I,3). As in render_instances, a collapsed axis
    preserves world but zeros normal and clears valid. Empty slots are zero.
    history_valid indicates a usable pose pair, independent of scale/clamping.
    """
    shape = current.instance_id.shape
    nenv, _ = shape
    dtype = current.xpos.dtype
    for frame in (current, previous):
        _validate(frame, nenv, dtype)
    start, stop, clock = (np.broadcast_to(np.asarray(value, np.float64), (nenv,))
                          for value in (previous.time, current.time, display_time))
    if not np.isfinite([start, stop, clock]).all():
        raise ValueError('expected finite times')
    continuous = (stop > start) & ~np.broadcast_to(np.asarray(reset, bool), (nenv,))
    fraction = np.ones(nenv)
    np.divide(np.clip(clock, start, stop) - start, stop - start, out=fraction, where=continuous)
    slots = np.full(shape, -1, np.intp)
    for env in np.flatnonzero(continuous):
        lookup = {identity: slot for slot, identity in enumerate(previous.instance_id[env]) if identity >= 0}
        slots[env] = [lookup.get(identity, -1) for identity in current.instance_id[env]]

    active = current.instance_id >= 0
    history = slots >= 0
    pos = current.xpos.copy()
    quat = np.zeros_like(current.xquat)
    quat[active] = _math.normalize(current.xquat[active])
    env, dest = np.nonzero(history & (fraction[:, None] < 1))
    source = slots[env, dest]
    weight = fraction[env, None].astype(dtype)
    pos[env, dest] = (1 - weight) * previous.xpos[env, source] + weight * pos[env, dest]
    old = _math.normalize(previous.xquat[env, source])
    quat[env, dest] = np.where(weight == 0, old, _slerp(old, quat[env, dest], weight))

    offset = np.broadcast_to(np.asarray(local_pos, dtype), (*shape, 3))[active]
    local = np.broadcast_to(np.asarray(local_mat, dtype), (*shape, 3, 3))[active]
    size = np.broadcast_to(np.asarray(scale, dtype), (*shape, 3))[active]
    ids = current.instance_id[active]
    composed = render_instances.run(pos[active][None], _math.quat_to_mat(quat[active])[None],
                                    np.arange(ids.size), offset, local, size, ids)
    world = np.zeros((*shape, 4, 4), dtype)
    normal = np.zeros((*shape, 3, 3), dtype)
    valid = np.zeros(shape, bool)
    world[active] = composed.world[0]
    normal[active] = composed.normal[0]
    valid[active] = composed.visible[0]
    return PoseSample(world, normal, current.instance_id.copy(), valid, history)
