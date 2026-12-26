"""Conservative same-frame occlusion for external pinhole views."""

from itertools import product
from typing import NamedTuple

import numpy as np


class RenderOcclusion(NamedTuple):
    visible: np.ndarray
    level: np.ndarray
    source: np.ndarray
    instance_id: np.ndarray
    count: np.ndarray


def build_depth_hierarchy(depth, valid):
    """Return farthest axial depths (E,C,H,W) through 1x1; infinity denotes a hole.

    A level L cell covers a 2**L square truncated at the right and bottom edges.
    Only real pixels participate, and every one must be valid to certify coverage.
    """
    depth = np.asarray(depth)
    valid = np.asarray(valid, bool)
    if depth.ndim != 4 or depth.dtype not in (np.float32, np.float64) or min(depth.shape[-2:]) < 1:
        raise ValueError('expected float32 or float64 depth (env, camera, height, width)')
    if valid.shape != depth.shape:
        raise ValueError('valid must match depth')
    image = np.where(valid & np.isfinite(depth) & (depth > 0), depth, np.inf)
    levels = [image]
    while image.shape[-2:] != (1, 1):
        for axis in (-1, -2):
            image = np.maximum.reduceat(image, np.arange(0, image.shape[axis], 2), axis=axis)
        levels.append(image)
    return tuple(levels)


def render_occlusion_hierarchy(world_aabb, visible, instance_id, world_to_clip, depth, valid) -> RenderOcclusion:
    """Filter render_visibility's original-order (E,I,6) bounds and (E,C,I) mask.

    Supply unpacked IDs broadcastable to (E,I), column-vector pinhole matrices
    (E,C,4,4) with w = axial depth, near z = -w, and matching top-down raster
    depth and validity (E,C,H,W). Touching the near plane or an empty viewport
    intersection bypasses occlusion. Equal depths survive.

    level is the finest level whose cell size spans the longer rounded-out
    rectangle side, or -1 for unqueried instances. Like visible it retains
    original order. source and instance_id pack survivors stably up to count
    per view, with -1 padding.
    """
    bounds = np.asarray(world_aabb)
    if bounds.ndim != 3 or bounds.shape[-1] != 6 or bounds.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 world_aabb (env, instance, 6)')
    keep = np.array(visible, dtype=bool, copy=True)
    clip = np.asarray(world_to_clip, dtype=bounds.dtype)
    if keep.ndim != 3 or keep.shape[::2] != bounds.shape[:2] or clip.shape != (*keep.shape[:2], 4, 4):
        raise ValueError('inconsistent visible or world_to_clip shape')
    hierarchy = build_depth_hierarchy(depth, valid)
    if hierarchy[0].shape[:2] != keep.shape[:2]:
        raise ValueError('depth must match the environment and camera axes')
    height, width = hierarchy[0].shape[-2:]
    env, camera, index = np.nonzero(keep)
    boxes = bounds[env, index]
    matrices = clip[env, camera]
    signs = np.array(list(product((-1, 1), repeat=3)), dtype=bounds.dtype)
    corners = boxes[:, None, :3] + signs * boxes[:, None, 3:]
    coords = corners @ matrices[:, :, :3].swapaxes(1, 2) + matrices[:, None, :, 3]
    axial = coords[..., 3]
    safe = np.all((axial > 0) & (coords[..., 2] > -axial), axis=1) & np.isfinite(coords).all(axis=(1, 2))
    active = np.flatnonzero(safe)
    distance = axial[active, :, None]
    ndc = np.clip(coords[active, :, :2], -distance, distance) / distance
    pixels = (1 + ndc * np.array([1, -1], bounds.dtype)) * np.array([width, height], bounds.dtype) / 2
    lower = np.floor(pixels.min(axis=1)).astype(np.intp)
    upper = np.ceil(pixels.max(axis=1)).astype(np.intp)
    extent = upper - lower
    span = extent.max(axis=1)
    pending = extent.min(axis=1) > 0
    level = np.full(keep.shape, -1, np.int32)
    for number, image in enumerate(hierarchy):
        rows = np.flatnonzero(pending & (span <= 1 << number))
        if not rows.size:
            continue
        pending[rows] = False
        selected = active[rows]
        view = env[selected], camera[selected]
        target = (*view, index[selected])
        level[target] = number
        left, top = (lower[rows] >> number).T
        right, bottom = ((upper[rows] - 1) >> number).T
        farthest = np.maximum.reduce([image[*view, row, col] for row in (top, bottom) for col in (left, right)])
        keep[target] = axial[selected].min(axis=1) <= farthest

    ids = np.broadcast_to(np.asarray(instance_id, np.int32), bounds.shape[:2])
    source = np.full(keep.shape, -1, np.int32)
    packed = np.full_like(source, -1)
    env, camera, index = np.nonzero(keep)
    slot = keep.cumsum(axis=-1, dtype=np.int32)[env, camera, index] - 1
    source[env, camera, slot] = index
    packed[env, camera, slot] = ids[env, index]
    return RenderOcclusion(keep, level, source, packed, keep.sum(axis=-1, dtype=np.int32))
