"""Directional shadow cascades for batched perspective cameras."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.lighting.shadow_filter.reference import shadow_filter


class CascadeProjection(NamedTuple):
    corners: np.ndarray
    bounds: np.ndarray
    light_matrix: np.ndarray


class CascadeShadow(NamedTuple):
    projection: CascadeProjection
    cascade: np.ndarray
    weight: np.ndarray
    visibility: np.ndarray


def cascade_projection(cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, overlap=0):
    """Fit world-to-clip matrices (E,C,K,4,4) for one directional light.

    Camera poses (E,C,3), (E,C,3,3) look along local -Z. Vertical FOV
    in degrees and width/height broadcast to C. Light travel direction
    broadcasts to (E,3). Positive (K+1,) or (C,K+1) axial distances include
    near and far. Extend each noninitial slice toward the eye by overlap
    (scalar in view units). Return world corners (near then far, TL/TR/BR/BL)
    and light-space min/max bounds, with +Z along the light rays.
    """
    dtype = cam_xpos.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 camera positions')
    if cam_xpos.ndim != 3 or cam_xpos.shape[-1] != 3 or cam_xmat.shape != (*cam_xpos.shape, 3):
        raise ValueError('expected (E,C,3) positions and (E,C,3,3) rotations')
    envs, cameras = cam_xpos.shape[:2]
    fovy = np.broadcast_to(np.asarray(cam_fovy, dtype), (cameras,))
    aspect = np.broadcast_to(np.asarray(aspect, dtype), (cameras,))
    if not np.all((fovy > 0) & (fovy < 180) & (aspect > 0) & np.isfinite(aspect)):
        raise ValueError('expected 0 < cam_fovy < 180 and positive finite aspect')
    splits = np.asarray(splits, dtype)
    overlap = np.asarray(overlap, dtype)
    if splits.ndim not in (1, 2) or splits.shape[-1] < 2:
        raise ValueError('splits must include near and far')
    splits = np.broadcast_to(splits, (cameras, splits.shape[-1]))
    widths = np.diff(splits)
    if not np.all(np.isfinite(splits) & (splits > 0)) or not np.all(widths > 0):
        raise ValueError('expected finite positive increasing splits')
    if overlap.ndim or not (0 <= overlap < np.inf) or np.any(overlap > widths[:, :-1]):
        raise ValueError('overlap must fit within each preceding cascade')

    near = splits[:, :-1].copy()
    near[:, 1:] -= overlap
    planes = np.stack((near, splits[:, 1:]), axis=-1)
    half = np.tan(np.deg2rad(fovy) / 2)
    extent = np.stack((half * aspect, half, np.ones_like(half)), axis=-1)
    signs = np.array([[-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, -1]], dtype)
    rays = (extent[:, None] * signs) @ cam_xmat.astype(dtype, copy=False).swapaxes(-1, -2)
    offsets = planes[..., None, None] * rays[:, :, None, None]
    corners = cam_xpos[:, :, None, None] + offsets.reshape(envs, cameras, near.shape[1], 8, 3)

    direction = np.broadcast_to(np.asarray(light_xdir, dtype), (envs, 3))
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero light direction')
    forward = direction / length
    up = np.where(np.abs(forward[:, 1:2]) < 0.99, [0, 1, 0], [0, 0, 1]).astype(dtype)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    basis = np.stack((right, np.cross(right, forward), forward), axis=1)
    local = corners @ basis[:, None, None].swapaxes(-1, -2)
    lower, upper = local.min(axis=-2), local.max(axis=-2)
    scale = 2 / (upper - lower)
    matrix = np.zeros((*lower.shape[:-1], 4, 4), dtype)
    matrix[..., :3, :3] = scale[..., None] * basis[:, None, None]
    matrix[..., :3, 3] = -(upper + lower) / (upper - lower)
    matrix[..., 3, 3] = 1
    return CascadeProjection(corners, np.stack((lower, upper), axis=-2), matrix)


def cascade_shadow(pnt, valid, cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, depth, overlap=0, bias=0):
    """Filter world points (E,C,...,3) against maps (E,C,K,H,W).

    valid is boolean (E,C,...); bias broadcasts to (E,C,K). Precision
    follows pnt. Each split belongs to the farther cascade; far is inclusive.
    weight is the next cascade's fraction over the last overlap units before
    an internal split. Invalid or out-of-range points return (-1,0,0).
    Off-map samples contribute zero without changing selection or weights.
    """
    if valid.ndim < 2 or pnt.shape != (*valid.shape, 3) or cam_xpos.shape != (*valid.shape[:2], 3):
        raise ValueError('expected matching environment, camera and point axes')
    dtype = pnt.dtype
    splits = np.asarray(splits, dtype)
    overlap = np.asarray(overlap, dtype)
    cam_xpos = np.asarray(cam_xpos, dtype)
    cam_xmat = np.asarray(cam_xmat, dtype)
    projection = cascade_projection(cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, overlap)
    envs, cameras, levels = projection.light_matrix.shape[:3]
    if depth.ndim != 5 or depth.shape[:3] != (envs, cameras, levels):
        raise ValueError('expected one depth map per environment, camera and cascade')
    batch = envs * cameras
    shape = (batch, *valid.shape[2:])
    points = pnt.reshape(*shape, 3)
    mask = valid.reshape(shape)
    samples = shadow_filter(points, projection.light_matrix.reshape(batch, levels, 4, 4),
                            depth.reshape(batch, levels, *depth.shape[-2:]),
                            np.broadcast_to(bias, depth.shape[:3]).reshape(batch, levels), mask)

    layout = (envs, cameras) + (1,) * (valid.ndim - 2)
    relative = pnt - cam_xpos.reshape(*layout, 3)
    with np.errstate(invalid='ignore'):
        view = -np.sum(relative * cam_xmat[..., 2].reshape(*layout, 3), axis=-1)
    edges = np.broadcast_to(splits, (cameras, levels + 1)).reshape(1, cameras, *layout[2:], levels + 1)
    inside = valid & (view >= edges[..., 0]) & (view <= edges[..., -1])
    index = np.sum(view[..., None] >= edges[..., 1:-1], axis=-1, dtype=np.int32)
    end = np.take_along_axis(edges, index[..., None] + 1, axis=-1)[..., 0]
    weight = np.zeros_like(view)
    blend = inside & (index < levels - 1) & (overlap > 0)
    np.divide(view - (end - overlap), overlap, out=weight, where=blend)
    weight = np.clip(weight, 0, 1)
    values = samples.visibility.reshape(*valid.shape, levels)
    current = np.take_along_axis(values, index[..., None], axis=-1)[..., 0]
    following = np.take_along_axis(values, np.minimum(index + 1, levels - 1)[..., None], axis=-1)[..., 0]
    visibility = (1 - weight) * current + weight * following
    return CascadeShadow(projection, np.where(inside, index, -1), weight, np.where(inside, visibility, 0))
