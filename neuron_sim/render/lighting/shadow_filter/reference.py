"""Four-tap percentage-closer filtering of light-space depth maps."""

from typing import NamedTuple

import numpy as np


class ShadowFilter(NamedTuple):
    visibility: np.ndarray
    projected: np.ndarray
    texel_rc: np.ndarray
    passed: np.ndarray


def shadow_filter(pnt, light_matrix, depth, bias, valid, *, light_valid=True):
    """Project (E,...,3) world points using their float32/64 precision.

    valid is boolean (E,...). Depth maps (E,L,H,W) and world-to-clip
    matrices (E,L,4,4) may omit E; bias and boolean light_valid broadcast
    to (E,L). Matrices act on column vectors. Require positive w and NDC
    in [-1,1] on all axes. Map +Y to the top and Z to [0,1] near to far.

    Return (E,...,L) visibility and projection mask, with TL,TR,BL,BR
    row/column pairs and comparison bits per projection. Clamp taps to
    edge. Invalid projections (including disabled lights or nonfinite
    inputs) have indices -1 and zero visibility. Invalid stored depths
    fail only their own comparison, without weight redistribution.
    For shade_surface use per_light * visibility[..., None] and projected.
    """
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3):
        raise ValueError('pnt must append three coordinates to valid')
    light_valid = np.asarray(light_valid)
    if pnt.dtype not in (np.float32, np.float64) or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 or float64 points and boolean masks')
    if depth.ndim not in (3, 4) or min(depth.shape[-2:]) == 0:
        raise ValueError('expected (L,H,W) or (E,L,H,W) depth with nonempty maps')
    nenv = valid.shape[0]
    nlight, height, width = depth.shape[-3:]
    if light_matrix.ndim not in (3, 4) or light_matrix.shape[-3:] != (nlight, 4, 4):
        raise ValueError('expected one 4x4 projection matrix per light')
    lights = (nenv, nlight)
    layout = (nenv,) + (1,) * (valid.ndim - 1) + (nlight,)
    matrix = np.broadcast_to(np.asarray(light_matrix, pnt.dtype), (*lights, 4, 4))
    maps = np.broadcast_to(np.asarray(depth, pnt.dtype), (*lights, height, width))
    offset = np.broadcast_to(np.asarray(bias, pnt.dtype), lights).reshape(layout)
    active = np.broadcast_to(light_valid, lights).reshape(layout)

    world = np.concatenate((pnt, np.ones((*valid.shape, 1), pnt.dtype)), axis=-1)
    with np.errstate(invalid='ignore', over='ignore'):
        clip = np.einsum('e...j,elij->e...li', world, matrix)
    xyz, divisor = clip[..., :3], clip[..., 3]
    projected = valid[..., None] & active & np.isfinite(offset) & np.isfinite(clip).all(axis=-1)
    projected &= (divisor > 0) & (np.abs(xyz) <= divisor[..., None]).all(axis=-1)
    ndc = np.divide(xyz, divisor[..., None], out=np.zeros_like(xyz), where=projected[..., None])
    col = (1 + ndc[..., 0]) * (width / 2) - 0.5
    row = (1 - ndc[..., 1]) * (height / 2) - 0.5
    receiver = (1 + ndc[..., 2]) * 0.5 - np.where(projected, offset, 0)

    left, top = np.floor(col), np.floor(row)
    rows = np.clip(top.astype(np.intp)[..., None] + [0, 0, 1, 1], 0, height - 1)
    cols = np.clip(left.astype(np.intp)[..., None] + [0, 1, 0, 1], 0, width - 1)
    env = np.arange(nenv).reshape((nenv,) + (1,) * (valid.ndim + 1))
    stored = maps[env, np.arange(nlight)[:, None], rows, cols]
    passed = projected[..., None] & (stored >= 0) & (stored <= 1) & (receiver[..., None] <= stored)
    dx, dy = col - left, row - top
    upper = (1 - dx) * passed[..., 0] + dx * passed[..., 1]
    lower = (1 - dx) * passed[..., 2] + dx * passed[..., 3]
    visibility = (1 - dy) * upper + dy * lower
    texel_rc = np.where(projected[..., None, None], np.stack((rows, cols), axis=-1), -1)
    return ShadowFilter(visibility, projected, texel_rc, passed)
