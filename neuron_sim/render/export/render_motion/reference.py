"""Two-frame screen motion for packed external-renderer instances."""

from typing import NamedTuple

import numpy as np


class MotionFrame(NamedTuple):
    instance_id: np.ndarray
    transform: np.ndarray
    count: np.ndarray
    world_to_clip: np.ndarray
    camera_id: np.ndarray


class RenderMotion(NamedTuple):
    previous_slot: np.ndarray
    current_xy: np.ndarray
    previous_xy: np.ndarray
    displacement: np.ndarray
    history_valid: np.ndarray


def _active(frame):
    nenv, ncam, capacity = frame.instance_id.shape
    views = (nenv, ncam)
    if (frame.transform.shape[:-2] != frame.instance_id.shape or frame.transform.shape[-2:] not in ((3, 4), (4, 4))
            or frame.world_to_clip.shape != (*views, 4, 4) or frame.camera_id.shape != views
            or frame.count.shape != views or np.any((frame.count < 0) | (frame.count > capacity))):
        raise ValueError('invalid packed frame shapes or counts')
    if frame.transform.dtype not in (np.float32, np.float64) or frame.world_to_clip.dtype != frame.transform.dtype:
        raise ValueError('expected matching float32 or float64 transforms and cameras')
    if any(field.dtype.kind not in 'iu' for field in (frame.instance_id, frame.count, frame.camera_id)):
        raise ValueError('expected integer IDs and counts')
    active = np.arange(capacity) < frame.count[..., None]
    if np.any(frame.instance_id[active] < 0):
        raise ValueError('active instance IDs must be nonnegative')
    return active


def _project(transform, clip, points):
    world = points @ transform[..., :3, :3].swapaxes(-1, -2) + transform[..., None, :3, 3]
    coords = world @ clip[..., :, :3].swapaxes(-1, -2) + clip[..., None, :, 3]
    weight = coords[..., 3]
    inside = (weight > 0) & np.all(np.abs(coords[..., :3]) <= weight[..., None], axis=-1)
    screen = np.zeros((*inside.shape, 2), transform.dtype)
    screen[inside] = coords[inside, :2] / weight[inside, None] * np.array([.5, -.5], transform.dtype) + .5
    return screen, inside


def render_motion(current: MotionFrame, previous: MotionFrame, local_points, reset=False) -> RenderMotion:
    """Match unique active IDs within each environment and camera channel.

    Frames use render_visibility's packed IDs (E,C,I), affine transforms and
    counts, plus world_to_clip (E,C,4,4) and camera_id (E,C). Capacities may
    differ. Changing camera ID or resetting an environment (E,) breaks history.
    local_points broadcasts to (E,C,I,P,3) in current order; the same local
    sample is projected in both frames. Coordinates are normalized [0,1] from
    top left. Only positive w and -w <= x,y,z <= w yield coordinates.

    previous_slot is -1 for unmatched slots. Unavailable coordinates are zero.
    Displacement is current minus previous, zero unless both projections are
    valid. history_valid has shape (E,C,I,P); coordinates append an xy axis.
    """
    active = _active(current)
    old_active = _active(previous)
    shape = active.shape
    dtype = current.transform.dtype
    if old_active.shape[:2] != shape[:2] or previous.transform.dtype != dtype:
        raise ValueError('frames must have matching views and precision')
    reset = np.broadcast_to(np.asarray(reset, bool), shape[:1])
    points = np.asarray(local_points, dtype=dtype)
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError('expected local samples ending in (points, 3)')
    points = np.broadcast_to(points, (*shape, points.shape[-2], 3))
    slots = np.full(shape, -1, np.int32)
    for env, camera in np.ndindex(shape[:2]):
        view = (env, camera)
        if reset[env] or current.camera_id[view] != previous.camera_id[view]:
            continue
        old_ids = previous.instance_id[view][old_active[view]]
        lookup = {identity: slot for slot, identity in enumerate(old_ids)}
        ids = current.instance_id[view][active[view]]
        if len(lookup) != len(old_ids) or len(set(ids)) != len(ids):
            raise ValueError('ambiguous instance history: duplicate active ID')
        slots[view][:len(ids)] = [lookup.get(identity, -1) for identity in ids]

    current_xy = np.zeros((*points.shape[:-1], 2), dtype)
    previous_xy = np.zeros_like(current_xy)
    valid = np.zeros(points.shape[:-1], bool)
    env, camera, _ = np.nonzero(active)
    current_xy[active], valid[active] = _project(
        current.transform[active], current.world_to_clip[env, camera], points[active])
    matched = slots >= 0
    env, camera, _ = np.nonzero(matched)
    previous_xy[matched], inside = _project(
        previous.transform[env, camera, slots[matched]], previous.world_to_clip[env, camera], points[matched])
    valid[matched] &= inside
    valid[~matched] = False
    displacement = np.where(valid[..., None], current_xy - previous_xy, 0)
    return RenderMotion(slots, current_xy, previous_xy, displacement, valid)
