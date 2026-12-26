"""World-anchored, rotation-stable directional shadow cascades."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.lighting.cascade_shadow.reference import cascade_projection


class StableCascades(NamedTuple):
    corners: np.ndarray
    bounds: np.ndarray
    aligned_bounds: np.ndarray
    texel_size: np.ndarray
    light_matrix: np.ndarray
    sample_matrix: np.ndarray


def run(cam_xpos, cam_xmat, cam_fovy, aspect, light_xdir, splits, resolution):
    """Fit one directional light per environment to each perspective camera.

    Poses (E,C,3), (E,C,3,3) look down local -Z. Vertical degrees and
    width/height broadcast to C, light travel direction to (E,3). Positive
    increasing axial splits (K+1,) or (C,K+1) include both endpoints.
    Integer (height,width) broadcasts to (E,C,K,2), both dimensions >= 2.

    Outputs start with (E,C,K). World corners are near then far, TL/TR/BR/BL.
    Tight and aligned min/max boxes use light +Z along the rays. XY pitch
    reserves one texel across the diameter for nearest-center snapping
    (ties toward +infinity). Small roundoff margins protect tangencies
    and depth endpoints. Column-vector matrices map world to [-1,1]
    clip space and to [0,1] UV-depth with top-left origin, respectively.
    """
    cam_xpos = np.asarray(cam_xpos)
    dtype = cam_xpos.dtype
    cam_xmat = np.asarray(cam_xmat, dtype)
    if cam_xpos.ndim != 3 or cam_xpos.shape[-1] != 3 or cam_xmat.shape != (*cam_xpos.shape, 3):
        raise ValueError('expected (E,C,3) positions and (E,C,3,3) rotations')
    if not np.isfinite(cam_xpos).all() or not np.isfinite(cam_xmat).all():
        raise ValueError('expected finite camera poses')
    envs, cameras = cam_xpos.shape[:2]
    origin = np.zeros((1, cameras, 3), dtype)
    identity = np.broadcast_to(np.eye(3, dtype=dtype), (1, cameras, 3, 3))
    local = cascade_projection(origin, identity, cam_fovy, aspect, (0, 0, -1), splits).corners
    midpoint = (local[..., 0, 2] + local[..., 4, 2]) / 2
    delta = local[..., 4, :].copy()
    delta[..., 2] -= midpoint
    eps = np.finfo(dtype).eps
    radius = np.linalg.norm(delta, axis=-1) * (1 + 4 * eps)
    center = cam_xpos[:, :, None] + midpoint[..., None] * cam_xmat[:, :, None, :, 2]
    corners = cam_xpos[:, :, None, None] + local @ cam_xmat[:, :, None].swapaxes(-1, -2)

    direction = np.asarray(light_xdir, dtype)
    if direction.shape[-1:] != (3,):
        raise ValueError('expected three light direction components')
    direction = np.broadcast_to(direction, (envs, 3))
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero light direction')
    forward = direction / length
    up = np.where(np.abs(forward[:, 1:2]) < 0.99, [0, 1, 0], [0, 0, 1]).astype(dtype)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    basis = np.stack((right, np.cross(right, forward), forward), axis=1)[:, None, None]
    light = corners @ basis.swapaxes(-1, -2)
    lower, upper = light.min(axis=-2), light.max(axis=-2)
    bounds = np.stack((lower, upper), axis=-2)

    resolution = np.asarray(resolution)
    if resolution.dtype.kind not in 'iu' or resolution.shape[-1:] != (2,) or np.any(resolution < 2):
        raise ValueError('expected integer (height,width) >= 2')
    size = np.broadcast_to(resolution[..., ::-1], (*lower.shape[:-1], 2)).astype(dtype)
    pitch = 2 * radius[..., None] / (size - 1)
    xy = np.einsum('...ij,...j->...i', basis[..., :2, :], center)
    snapped = np.floor(xy / pitch + 0.5) * pitch
    half = pitch * size / 2
    aligned = bounds.copy()
    aligned[..., 0, :2] = snapped - half
    aligned[..., 1, :2] = snapped + half
    guard = 8 * eps * np.abs(corners).sum(axis=-1).max(axis=-1)
    aligned[..., 0, 2] -= guard
    aligned[..., 1, 2] += guard

    scale = np.empty_like(lower)
    scale[..., :2] = 1 / half
    scale[..., 2] = 2 / (aligned[..., 1, 2] - aligned[..., 0, 2])
    matrix = np.zeros((*lower.shape[:-1], 4, 4), dtype)
    matrix[..., :3, :3] = scale[..., None] * basis
    matrix[..., :2, 3] = -snapped * scale[..., :2]
    matrix[..., 2, 3] = -(upper[..., 2] + lower[..., 2]) * 0.5 * scale[..., 2]
    matrix[..., 3, 3] = 1
    sample = matrix.copy()
    sample[..., 1, :] *= -1
    sample[..., :3, :] *= 0.5
    sample[..., :3, 3] += 0.5
    return StableCascades(corners, bounds, aligned, pitch, matrix, sample)
