"""Shared directional shadow projections for batches of camera frusta."""

from typing import NamedTuple

import numpy as np


class ShadowCameraUnion(NamedTuple):
    bounds: np.ndarray
    aligned_bounds: np.ndarray
    light_matrix: np.ndarray
    covered: np.ndarray
    active: np.ndarray


def run(corners, light_xdir, resolution, valid=True, *, clip_bounds=None):
    """Fit each level of world corners (E,C,K,8,3) from cascade_projection.

    Light rays broadcast to (E,3). Inner atlas (height,width) broadcasts
    to (E,K,2), with at least two texels per axis. Boolean valid accepts
    (E,C) or broadcasts to (E,C,K). Optional light-space min/max limits
    broadcast to (E,K,2,3). Clipping is conservative at camera AABB level:
    covered (E,C,K) requires positive volume after clipping.

    Return tight and padded boxes (E,K,2,3), world-to-NDC matrices
    (E,K,4,4) and masks. Reserve one texel of total XY padding so snapping
    the center to the nearest texel (ties toward +inf) never loses an edge.
    Depth follows the rays and is not snapped. Inactive (E,K) slots are zero.
    """
    corners, resolution, valid = map(np.asarray, (corners, resolution, valid))
    dtype = corners.dtype
    if dtype not in (np.float32, np.float64) or valid.dtype != np.bool_ or resolution.dtype.kind not in 'iu':
        raise TypeError('expected float32/64 corners, boolean valid and integer resolution')
    if corners.ndim != 5 or corners.shape[-2:] != (8, 3):
        raise ValueError('expected (E,C,K,8,3) world corners')
    envs, cameras, levels = corners.shape[:3]
    if valid.ndim == 2:
        valid = valid[..., None]
    valid = np.broadcast_to(valid, (envs, cameras, levels))
    if resolution.shape[-1:] != (2,) or np.any(resolution < 2):
        raise ValueError('expected (height,width) with both dimensions >= 2')
    size = np.broadcast_to(resolution[..., ::-1], (envs, levels, 2)).astype(dtype)

    direction = np.broadcast_to(np.asarray(light_xdir, dtype), (envs, 3))
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero light direction')
    forward = direction / length
    up = np.where(np.abs(forward[:, 1:2]) < 0.99, [0, 1, 0], [0, 0, 1]).astype(dtype)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    basis = np.stack((right, np.cross(right, forward), forward), axis=1)

    covered = valid & np.isfinite(corners).all(axis=(-2, -1))
    local = np.where(covered[..., None, None], corners, 0) @ basis[:, None, None].swapaxes(-1, -2)
    lower, upper = local.min(axis=-2), local.max(axis=-2)
    if clip_bounds is not None:
        limits = np.broadcast_to(np.asarray(clip_bounds, dtype), (envs, levels, 2, 3))
        lower = np.maximum(lower, limits[:, None, :, 0])
        upper = np.minimum(upper, limits[:, None, :, 1])
    covered &= (lower < upper).all(axis=-1)
    active = covered.any(axis=1)
    low = np.min(lower, axis=1, where=covered[..., None], initial=np.inf)
    high = np.max(upper, axis=1, where=covered[..., None], initial=-np.inf)
    low = np.where(active[..., None], low, 0)
    high = np.where(active[..., None], high, 0)
    bounds = np.stack((low, high), axis=-2)

    span = np.where(active[..., None], high - low, 1)
    center = (low + high) / 2
    pitch = span[..., :2] / (size - 1)
    center[..., :2] = np.floor(center[..., :2] / pitch + 0.5) * pitch
    span[..., :2] = pitch * size
    aligned = bounds.copy()
    half = np.where(active[..., None], span[..., :2] / 2, 0)
    aligned[..., 0, :2] = center[..., :2] - half
    aligned[..., 1, :2] = center[..., :2] + half
    matrix = np.zeros((envs, levels, 4, 4), dtype)
    scale = np.where(active[..., None], 2 / span, 0)
    matrix[..., :3, :3] = scale[..., None] * basis[:, None]
    matrix[..., :3, 3] = -center * scale
    matrix[..., 3, 3] = active
    return ShadowCameraUnion(bounds, aligned, matrix, covered, active)
