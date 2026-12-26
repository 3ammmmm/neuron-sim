"""Batched blocker search and variable-width percentage-closer filtering."""

from typing import NamedTuple

import numpy as np


class SoftShadow(NamedTuple):
    blocker_count: np.ndarray
    filter_radius: np.ndarray
    visibility: np.ndarray
    projected: np.ndarray


def soft_shadow(pnt, light_matrix, depth, bias, valid, light_size, *, light_valid=True):
    """Return (E,...,L) arrays in light order, using pnt's float32/64 precision.

    World points (E,...,3), boolean valid (E,...), column-vector clip
    matrices (E,L,4,4) and depth maps (E,L,H,W) follow shadow_filter.
    Matrices and maps may omit E. Bias, nonnegative light_size in texels
    and boolean light_valid broadcast to (E,L). Require positive w and
    all NDC axes in [-1,1]; +Y is up. Invalid projections, masks or light
    parameters yield False and zero numeric outputs.

    Use normalized map depth z as a distance proxy. Search a unit-spaced
    3x3 grid for depths below z-bias. With mean blocker depth d, radius
    is light_size * (z-d)/d clipped to [0,max(H,W)]; zero d saturates
    for positive separation and size. No blockers means radius 0 and
    visibility 1. Otherwise average 5x5 comparisons spanning +/-radius.
    Both grids use nearest texels, clamping and counting repeated taps.
    Stored values outside [0,1] or nonfinite neither block nor pass.
    """
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3):
        raise ValueError('pnt must append three coordinates to valid')
    dtype = pnt.dtype
    light_valid = np.asarray(light_valid)
    if dtype not in (np.float32, np.float64) or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 or float64 points and boolean masks')
    if depth.ndim not in (3, 4) or min(depth.shape[-2:]) == 0:
        raise ValueError('expected nonempty (L,H,W) or (E,L,H,W) maps')
    nlight, height, width = depth.shape[-3:]
    if light_matrix.ndim not in (3, 4) or light_matrix.shape[-3:] != (nlight, 4, 4):
        raise ValueError('expected one 4x4 matrix per light')
    nenv = valid.shape[0]
    lights = (nenv, nlight)
    layout = (nenv,) + (1,) * (valid.ndim - 1) + (nlight,)
    matrix = np.broadcast_to(np.asarray(light_matrix, dtype), (*lights, 4, 4))
    maps = np.broadcast_to(np.asarray(depth, dtype), (*lights, height, width))
    offset = np.broadcast_to(np.asarray(bias, dtype), lights).reshape(layout)
    size = np.broadcast_to(np.asarray(light_size, dtype), lights).reshape(layout)
    active = np.broadcast_to(light_valid, lights).reshape(layout)

    world = np.concatenate((pnt, np.ones((*valid.shape, 1), dtype)), axis=-1)
    with np.errstate(invalid='ignore', over='ignore'):
        clip = np.einsum('e...j,elij->e...li', world, matrix)
    xyz, divisor = clip[..., :3], clip[..., 3]
    projected = valid[..., None] & active & np.isfinite(offset) & np.isfinite(size) & (size >= 0)
    projected &= np.isfinite(clip).all(axis=-1) & (divisor > 0) & (np.abs(xyz) <= divisor[..., None]).all(axis=-1)
    ndc = np.divide(xyz, divisor[..., None], out=np.zeros_like(xyz), where=projected[..., None])
    col = (1 + ndc[..., 0]) * (width / 2)
    row = (1 - ndc[..., 1]) * (height / 2)
    receiver = (1 + ndc[..., 2]) * 0.5
    threshold = receiver - np.where(projected, offset, 0)
    env = np.arange(nenv).reshape((nenv,) + (1,) * valid.ndim)

    def sample(delta_row, delta_col):
        rows = np.clip(row + delta_row, 0, height - 1).astype(np.intp)
        cols = np.clip(col + delta_col, 0, width - 1).astype(np.intp)
        stored = maps[env, np.arange(nlight), rows, cols]
        return stored, (stored >= 0) & (stored <= 1)

    count = np.zeros(projected.shape, np.int32)
    total = np.zeros_like(receiver)
    for vertical in (-1, 0, 1):
        for horizontal in (-1, 0, 1):
            stored, usable = sample(vertical, horizontal)
            blocked = projected & usable & (stored < threshold)
            count += blocked
            total += np.where(blocked, stored, 0)

    mean = total / np.maximum(count, 1).astype(dtype)
    gap = np.maximum(receiver - mean, 0)
    spread = (count > 0) & (gap > 0) & (size > 0)
    limit = max(height, width)
    radius = np.where(spread, dtype.type(limit), dtype.type(0))
    with np.errstate(over='ignore'):
        np.divide(np.where(spread, size, 0) * gap, mean, out=radius, where=spread & (mean > 0))
    np.minimum(radius, limit, out=radius)

    passed = np.zeros_like(receiver)
    grid = (-1, -0.5, 0, 0.5, 1)
    for vertical in grid:
        for horizontal in grid:
            stored, usable = sample(vertical * radius, horizontal * radius)
            passed += usable & (stored >= threshold)
    visibility = np.where(projected, np.where(count == 0, 1, passed / len(grid)**2), 0)
    return SoftShadow(count, radius, visibility, projected)
