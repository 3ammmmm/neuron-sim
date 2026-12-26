"""Stable, per-view commits for packed external render instances."""

from typing import NamedTuple

import numpy as np


class InstanceFrame(NamedTuple):
    instance_id: np.ndarray
    generation: np.ndarray
    transform: np.ndarray
    resource_id: np.ndarray
    count: np.ndarray
    camera_id: np.ndarray


class InstanceRecords(NamedTuple):
    instance_id: np.ndarray
    generation: np.ndarray
    count: np.ndarray
    camera_id: np.ndarray
    transform: np.ndarray | None = None
    resource_id: np.ndarray | None = None


class RenderInstanceDelta(NamedTuple):
    removed: InstanceRecords
    added: InstanceRecords
    pose: InstanceRecords
    resource: InstanceRecords
    target: InstanceRecords


def _active(frame):
    shape = frame.instance_id.shape
    if (len(shape) != 3 or frame.generation.shape != shape or frame.resource_id.shape != shape
            or frame.count.shape != shape[:2] or frame.camera_id.shape != shape[:2]
            or frame.transform.shape[:-2] != shape or frame.transform.shape[-2:] not in ((3, 4), (4, 4))):
        raise ValueError('invalid packed instance layout')
    if (frame.instance_id.dtype.kind != 'i' or frame.transform.dtype not in (np.float32, np.float64)
            or any(field.dtype.kind not in 'iu' for field in
                   (frame.generation, frame.resource_id, frame.camera_id, frame.count))):
        raise ValueError('expected signed instance IDs, integer metadata and float32/64 transforms')
    if np.any((frame.count < 0) | (frame.count > shape[2])):
        raise ValueError('invalid active count')
    active = np.arange(shape[2]) < frame.count[..., None]
    if np.any(frame.instance_id[active] < 0) or np.any(frame.generation[active] < 0):
        raise ValueError('negative active identity or generation')
    return active


def _slots(frame, view):
    slots = {}
    for slot in range(frame.count[view]):
        key = (int(frame.instance_id[view][slot]), int(frame.generation[view][slot]))
        if key in slots:
            raise ValueError('duplicate active instance identity')
        slots[key] = slot
    return slots


def _pack(frame, mask, *, pose=False, resource=False):
    env, camera, source = np.nonzero(mask)
    dest = mask.cumsum(axis=2)[env, camera, source] - 1

    def gather(values, fill=0):
        result = np.full(values.shape, fill, values.dtype)
        result[env, camera, dest] = values[env, camera, source]
        return result

    return InstanceRecords(gather(frame.instance_id, -1), gather(frame.generation), mask.sum(axis=2, dtype=np.int32),
                           frame.camera_id.copy(order='C'), gather(frame.transform) if pose else None,
                           gather(frame.resource_id) if resource else None)


def render_instance_delta(current: InstanceFrame, previous: InstanceFrame, reset=False) -> RenderInstanceDelta:
    """Diff active prefixes of (E,C,I) tables; capacities may differ.

    Each (environment, channel, camera_id) owns a map keyed by (instance_id,
    generation). A camera switch or reset (E,) retires the whole old view.
    resource_id identifies a resource binding, including its revision.
    Affine transforms (3x4 or 4x4) are compared byte-for-byte.

    Apply removed in previous order, then added, pose and resource in current
    order. Additions carry both fields; surviving keys can have both updates.
    Gather by target keys to recover current slot order even for pure moves.
    Only the first count entries per view are valid; padding IDs are -1.
    """
    active = _active(current)
    removed = _active(previous)
    if (active.shape[:2] != removed.shape[:2] or current.transform.shape[-2:] != previous.transform.shape[-2:]
            or current.transform.dtype != previous.transform.dtype):
        raise ValueError('incompatible views or transform layout')
    reset = np.broadcast_to(np.asarray(reset, bool), active.shape[:1])
    history = np.full(active.shape, -1, np.intp)
    for env, camera in np.ndindex(active.shape[:2]):
        view = (env, camera)
        old = _slots(previous, view)
        new = _slots(current, view)
        if reset[env] or int(previous.camera_id[view]) != int(current.camera_id[view]):
            continue
        for key, dest in new.items():
            if key in old:
                history[view][dest] = old[key]
                removed[view][old[key]] = False

    pose = np.zeros_like(active)
    resource = np.zeros_like(active)
    matched = np.nonzero(history >= 0)
    prior = (*matched[:2], history[matched])
    old_pose = np.ascontiguousarray(previous.transform[prior])
    new_pose = np.ascontiguousarray(current.transform[matched])
    pose[matched] = (old_pose.view(np.uint8) != new_pose.view(np.uint8)).any(axis=(1, 2))
    resource[matched] = previous.resource_id[prior] != current.resource_id[matched]
    return RenderInstanceDelta(
        _pack(previous, removed),
        _pack(current, active & (history < 0), pose=True, resource=True),
        _pack(current, pose, pose=True),
        _pack(current, resource, resource=True),
        _pack(current, active),
    )
