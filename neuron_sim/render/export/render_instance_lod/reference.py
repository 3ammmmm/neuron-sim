"""Screen-space detail selection for visible external-renderer instances."""

from itertools import product
from typing import NamedTuple

import numpy as np


class LodHistory(NamedTuple):
    camera_id: np.ndarray
    instance_id: np.ndarray
    level: np.ndarray


class RenderInstanceLod(NamedTuple):
    pixel_size: np.ndarray
    near_clipped: np.ndarray
    history_valid: np.ndarray
    level: np.ndarray
    source: np.ndarray
    instance_id: np.ndarray
    count: np.ndarray
    history: LodHistory


def _project(bounds, clip, resolution):
    signs = np.array(list(product((-1, 1), repeat=3)), dtype=bounds.dtype)
    corners = bounds[:, None, :3] + signs * bounds[:, None, 3:]
    coords = corners @ clip[:, :, :3].transpose(0, 2, 1) + clip[:, None, :, 3]
    distance = coords[..., 2] + coords[..., 3]
    inside = distance >= 0
    start = np.repeat(np.arange(8), 3)
    end = start ^ np.tile([1, 2, 4], 8)
    box, edge = np.nonzero(inside[:, start] & ~inside[:, end])
    front, back = start[edge], end[edge]
    depth = distance[box, front]
    fraction = depth / (depth - distance[box, back])
    first = coords[box, front]
    intersections = first + fraction[:, None] * (coords[box, back] - first)

    row, vertex = np.nonzero(inside)
    points = np.concatenate((coords[row, vertex], intersections))
    rows = np.concatenate((row, box))
    if np.any(points[:, 3] <= 0) or np.any(~inside.any(axis=1)):
        raise ValueError('visible box has no valid near-clipped projection')
    xy = points[:, :2] / points[:, 3:]
    low = np.full((len(bounds), 2), np.inf, bounds.dtype)
    high = -low
    np.minimum.at(low, rows, xy)
    np.maximum.at(high, rows, xy)
    return ((high - low) * resolution * .5).max(axis=1), ~inside.all(axis=1)


def _match(ids, cameras, visible, previous, reset):
    old = np.full(visible.shape, -1, np.int32)
    if previous is not None:
        if (previous.camera_id.shape != cameras.shape or previous.level.shape != previous.instance_id.shape
                or previous.level.ndim != 3 or previous.level.shape[:2] != cameras.shape):
            raise ValueError('incompatible history shapes')
    for env, camera in np.ndindex(cameras.shape):
        view = env, camera
        active = visible[view]
        current = ids[env, active]
        if len(set(current)) != len(current):
            raise ValueError('duplicate visible instance ID')
        if previous is None or reset[env] or previous.camera_id[view] != cameras[view]:
            continue
        entries = zip(previous.instance_id[view], previous.level[view], strict=True)
        lookup = {identity: level for identity, level in entries if level >= 0}
        old[view][active] = [lookup.get(identity, -1) for identity in current]
    return old


def render_instance_lod(world_aabb, visible, instance_id, world_to_clip, camera_id, resolution,
                        thresholds, hysteresis=0., previous=None, reset=False) -> RenderInstanceLod:
    """Select level 0 (finest) through len(thresholds) for each visible box.

    Use render_visibility's world_aabb (E,I,6), visible (E,C,I), original
    instance IDs (E,I) and column-vector world_to_clip (E,C,4,4). Camera IDs
    and pixel (width,height) broadcast to (E,C) and (E,C,2). Size is the
    longer projected side after clipping at z=-w, without viewport clamping.

    Positive descending pixel thresholds T include equality on the finer
    side. With history, refine at T*(1+h), coarsen below T*(1-h). Match
    previous history by environment, channel, camera and visible instance ID;
    reset (E,) breaks matches. Hidden entries have zero size and level -1.

    source and instance_id pack visible rows by increasing level, stable
    within groups, padded with -1. count (E,C,L) gives group lengths.
    Other per-instance fields and the new history retain original order.
    """
    bounds = np.asarray(world_aabb)
    dtype = bounds.dtype
    if bounds.ndim != 3 or bounds.shape[-1] != 6 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 world_aabb (env, instance, 6)')
    visible = np.asarray(visible, bool)
    clip = np.asarray(world_to_clip, dtype=dtype)
    if (visible.ndim != 3 or visible.shape[::2] != bounds.shape[:2]
            or clip.shape != (*visible.shape[:2], 4, 4)):
        raise ValueError('incompatible visibility or camera shapes')
    views = visible.shape[:2]
    ids = np.broadcast_to(instance_id, bounds.shape[:2])
    cameras = np.broadcast_to(camera_id, views)
    if (any(field.dtype.kind not in 'iu' or np.any(field < 0) for field in (ids, cameras))
            or np.any(ids > np.iinfo(np.int32).max)):
        raise ValueError('expected nonnegative integer IDs and int32 instance IDs')
    ids = ids.astype(np.int32, copy=False)
    pixels = np.broadcast_to(np.asarray(resolution, dtype=dtype), (*views, 2))
    limits = np.asarray(thresholds, dtype=dtype)
    margin = np.asarray(hysteresis, dtype=dtype)
    if (limits.ndim != 1 or not np.isfinite(limits).all() or np.any(limits <= 0) or np.any(np.diff(limits) >= 0)
            or margin.ndim or not 0 <= margin < 1 or not np.isfinite(pixels).all() or np.any(pixels <= 0)):
        raise ValueError('expected descending positive thresholds, 0 <= hysteresis < 1 and positive resolution')

    old = _match(ids, cameras, visible, previous, np.broadcast_to(reset, views[:1]))
    size = np.zeros(visible.shape, dtype)
    clipped = np.zeros_like(visible)
    env, camera, source = np.nonzero(visible)
    size[visible], clipped[visible] = _project(bounds[env, source], clip[env, camera], pixels[env, camera])
    level = np.zeros(visible.shape, np.int32)
    for boundary, limit in enumerate(limits):
        adjusted = np.where(old > boundary, limit * (1 + margin), limit * (1 - margin))
        level += size < np.where(old < 0, limit, adjusted)
    level[~visible] = -1

    count = np.zeros((*views, len(limits) + 1), np.int32)
    np.add.at(count, (env, camera, level[visible]), 1)
    order = np.argsort(np.where(visible, level, len(limits) + 1), axis=-1, kind='stable')
    packed = np.take_along_axis(visible, order, axis=-1)
    grouped = np.take_along_axis(ids[:, None], order, axis=-1)
    history = LodHistory(cameras.copy(), np.where(visible, ids[:, None], -1), level.copy())
    return RenderInstanceLod(size, clipped, old >= 0, level, np.where(packed, order, -1).astype(np.int32),
                             np.where(packed, grouped, -1), count, history)
