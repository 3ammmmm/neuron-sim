"""Batched world bounds and conservative visibility for external renderers."""

from typing import NamedTuple

import numpy as np


class RenderVisibility(NamedTuple):
    world_aabb: np.ndarray
    visible: np.ndarray
    instance_id: np.ndarray
    transform: np.ndarray
    count: np.ndarray


def render_visibility(transform, local_aabb, world_to_clip, instance_id, instance_layer, camera_layer, enabled):
    """Cull affine instances against -w <= x,y,z <= w (column vectors).

    transform: (env, instance, 3, 4) or homogeneous (env, instance, 4, 4).
    local_aabb: center and nonnegative half sizes, broadcast to (env, instance, 6).
    world_to_clip: (env, camera, 4, 4). Floating precision follows transform.
    Nonnegative int32 IDs, instance layer bits and enabled flags broadcast to
    (env, instance); camera layer bits broadcast to (env, camera). Layer masks are
    integers of up to 64 bits, signed or unsigned; an instance passes the layer test
    when it shares at least one bit with the camera.

    world_aabb retains instance order. visible indexes original instances per
    camera; the first count slots of instance_id and transform hold survivors
    in input order. Unused slots contain -1 and zero matrices respectively.
    """
    transform = np.asarray(transform)
    nenv, ninstance, rows, columns = transform.shape
    if rows not in (3, 4) or columns != 4 or transform.dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 affine transforms with 3 or 4 rows and 4 columns")
    clip = np.asarray(world_to_clip, dtype=transform.dtype)
    if clip.ndim != 4 or clip.shape[0] != nenv or clip.shape[2:] != (4, 4):
        raise ValueError("world_to_clip must have shape (env, camera, 4, 4)")

    shape = (nenv, ninstance)
    bounds = np.broadcast_to(np.asarray(local_aabb, dtype=transform.dtype), (*shape, 6))
    linear = transform[..., :3, :3]
    center = (linear @ bounds[..., :3, None])[..., 0] + transform[..., :3, 3]
    extent = (np.abs(linear) @ bounds[..., 3:, None])[..., 0]
    world_aabb = np.concatenate((center, extent), axis=-1)

    layers = np.broadcast_to(instance_layer, shape)
    cameras = np.broadcast_to(camera_layer, clip.shape[:2])
    visible = (cameras[..., None] & layers[:, None, :]) != 0
    visible &= np.broadcast_to(np.asarray(enabled, bool), shape)[:, None, :]
    for axis in range(3):
        for sign in (-1, 1):
            plane = clip[..., 3, :] + sign * clip[..., axis, :]
            normal = plane[..., :3]
            distance = normal @ center.swapaxes(1, 2) + plane[..., 3:]
            radius = np.abs(normal) @ extent.swapaxes(1, 2)
            visible &= distance >= -radius

    ids = np.broadcast_to(np.asarray(instance_id, np.int32), shape)
    packed_ids = np.full(visible.shape, -1, np.int32)
    packed = np.zeros((*visible.shape, rows, columns), transform.dtype)
    env, camera, source = np.nonzero(visible)
    slot = np.cumsum(visible, axis=-1, dtype=np.int32)[env, camera, source] - 1
    packed_ids[env, camera, slot] = ids[env, source]
    packed[env, camera, slot] = transform[env, source]
    return RenderVisibility(world_aabb, visible, packed_ids, packed, visible.sum(axis=-1, dtype=np.int32))
