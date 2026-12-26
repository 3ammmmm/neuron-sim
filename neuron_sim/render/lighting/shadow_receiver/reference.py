"""Receiver-plane depth bias and bilinear percentage-closer filtering."""

from typing import NamedTuple

import numpy as np


class ReceiverProjection(NamedTuple):
    matrix: np.ndarray
    inverse: np.ndarray
    valid: np.ndarray


class ShadowReceiver(NamedTuple):
    receiver_depth: np.ndarray
    bias: np.ndarray
    visibility: np.ndarray
    projected: np.ndarray


def build_shadow_receiver(light_matrix):
    """Snapshot (E,L,4,4) or shared (L,4,4) world-to-clip transforms."""
    matrix = np.array(light_matrix, copy=True)
    if matrix.ndim not in (3, 4) or matrix.shape[-2:] != (4, 4):
        raise ValueError('expected a 4x4 matrix per light')
    if matrix.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 matrices')
    identity = np.eye(4, dtype=matrix.dtype)
    valid = np.isfinite(matrix).all(axis=(-2, -1))
    matrix[~valid] = identity
    valid &= np.linalg.slogdet(matrix)[0] != 0
    matrix[~valid] = identity
    with np.errstate(over='ignore'):
        inverse = np.linalg.inv(matrix)
    valid &= np.isfinite(inverse).all(axis=(-2, -1))
    return ReceiverProjection(matrix, inverse, valid)


def _visibility(ndc, maps, threshold, projected):
    nenv, nlight, height, width = maps.shape
    col = (1 + ndc[..., 0]) * (width / 2) - 0.5
    row = (1 - ndc[..., 1]) * (height / 2) - 0.5
    top, left = np.floor(row), np.floor(col)
    rows = np.clip(top.astype(np.intp)[..., None] + [0, 0, 1, 1], 0, height - 1)
    cols = np.clip(left.astype(np.intp)[..., None] + [0, 1, 0, 1], 0, width - 1)
    env = np.arange(nenv).reshape((nenv,) + (1,) * projected.ndim)
    stored = maps[env, np.arange(nlight)[:, None], rows, cols]
    passed = projected[..., None] & (stored >= 0) & (stored <= 1) & (threshold[..., None] <= stored)
    horizontal, vertical = col - left, row - top
    upper = (1 - horizontal) * passed[..., 0] + horizontal * passed[..., 1]
    lower = (1 - horizontal) * passed[..., 2] + horizontal * passed[..., 3]
    return (1 - vertical) * upper + vertical * lower


def shadow_receiver(pnt, normal, light_matrix, depth, valid, *, normal_offset=0, bias=0,
                    slope_scale=0, max_bias=1, light_valid=True):
    """Offset (E,...,3) world points along unit geometric normals, then project.

    Pass raw matrices or a matching-precision ReceiverProjection. Maps are
    (E,L,H,W) or (L,H,W), valid is boolean (E,...). Nonnegative parameters
    and boolean light_valid broadcast to (E,L). normal_offset is in world
    units; normals should point toward the lit side. Bias is the constant
    plus slope_scale times the largest absolute normalized depth change per
    texel on the shifted plane, capped at max_bias (also at grazing).

    Return (E,...,L) unbiased reprojected depth, applied bias, visibility
    and projection mask. Invalid projections give zeros. Compare depth-bias
    inclusively at four clamped taps; invalid map values fail their tap.
    """
    dtype = pnt.dtype
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3) or normal.shape != pnt.shape:
        raise ValueError('expected one world point and normal per surface')
    light_valid = np.asarray(light_valid)
    if dtype not in (np.float32, np.float64) or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32/64 points and boolean masks')
    if depth.ndim not in (3, 4) or min(depth.shape[-2:]) == 0:
        raise ValueError('expected nonempty (L,H,W) or (E,L,H,W) maps')
    projection = light_matrix
    if not isinstance(projection, ReceiverProjection):
        projection = build_shadow_receiver(np.asarray(light_matrix, dtype))
    if projection.matrix.dtype != dtype:
        raise TypeError('build projection in point precision')
    nlight, height, width = depth.shape[-3:]
    if projection.matrix.shape[-3] != nlight:
        raise ValueError('expected one matrix per map')
    lights = (len(valid), nlight)
    layout = (len(valid),) + (1,) * (valid.ndim - 1) + (nlight,)
    maps = np.broadcast_to(np.asarray(depth, dtype), (*lights, height, width))
    matrix = np.broadcast_to(projection.matrix, (*lights, 4, 4))
    inverse = np.broadcast_to(projection.inverse, matrix.shape)
    active = np.broadcast_to(projection.valid, lights) & np.broadcast_to(light_valid, lights)
    params = [np.broadcast_to(np.asarray(value, dtype), lights).reshape(layout)
              for value in (normal_offset, bias, slope_scale, max_bias)]
    offset, base, scale, limit = params
    projected = valid[..., None] & active.reshape(layout)
    for value in params:
        projected &= np.isfinite(value) & (value >= 0)

    normal = np.asarray(normal, dtype)
    magnitude = np.max(np.abs(normal), axis=-1, keepdims=True)
    projected &= np.isfinite(magnitude) & (magnitude > 0)
    with np.errstate(invalid='ignore', over='ignore'):
        unit = normal / np.where(magnitude > 0, magnitude, 1)
        unit /= np.where(magnitude > 0, np.linalg.norm(unit, axis=-1, keepdims=True), 1)
        shifted = pnt[..., None, :] + offset[..., None] * unit[..., None, :]
        clip = np.einsum('e...lj,elij->e...li', shifted, matrix[..., :3]) + matrix[..., 3].reshape(*layout, 4)
        distance = -np.sum(shifted * unit[..., None, :], axis=-1)
        plane = np.einsum('e...j,elji->e...li', unit, inverse[..., :3, :3])
        plane += distance[..., None] * inverse[..., 3, :3].reshape(*layout, 3)

    divisor = clip[..., 3]
    projected &= np.isfinite(clip).all(axis=-1) & np.isfinite(plane).all(axis=-1)
    projected &= (divisor > 0) & (np.abs(clip[..., :3]) <= divisor[..., None]).all(axis=-1)
    ndc = np.divide(clip[..., :3], divisor[..., None], out=np.zeros_like(plane), where=projected[..., None])
    receiver = np.where(projected, (ndc[..., 2] + 1) / 2, 0)

    horizontal, vertical, axial = np.moveaxis(np.abs(plane), -1, 0)
    rise = np.maximum(horizontal / width, vertical / height)
    with np.errstate(over='ignore', invalid='ignore'):
        extra = np.divide(scale * rise, axial, out=np.zeros_like(rise), where=axial > 0)
        extra = np.where((axial == 0) & (scale > 0), limit, extra)
        applied = np.where(projected, np.minimum(base + extra, limit), 0)

    visibility = _visibility(ndc, maps, receiver - applied, projected)
    return ShadowReceiver(receiver, applied, visibility, projected)
