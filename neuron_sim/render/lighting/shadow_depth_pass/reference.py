"""Light-space depth rasterization for shadow_filter."""

from typing import NamedTuple

import numpy as np


class ShadowDepth(NamedTuple):
    depth: np.ndarray
    valid: np.ndarray


def _rasterize(clip, distance, near, far, active, pixels):
    """Clip at sample centers in homogeneous coordinates, before dividing by w.

    The adjugate of the three (x,y,w) columns maps (u,v,1) to triangle
    barycentrics scaled by det/w. Orient both windings for positive w.
    The common positive scale cancels in plane tests and in z/w, even
    when an original vertex is on or behind the light's eye plane.
    """
    first, second, third = np.moveaxis(clip[..., [0, 1, 3]], -2, 0)
    edges = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=-2)
    determinant = np.sum(first * edges[..., 0, :], axis=-1)
    edges *= np.sign(determinant)[..., None, None]
    weights = edges @ pixels
    covered = (active & (determinant != 0) & np.isfinite(determinant))[..., None]
    covered = covered & (weights >= 0).all(axis=-2)

    def interpolate(values):
        return np.einsum('...v,...vp->...p', values, weights)

    covered &= interpolate(distance - near) >= 0
    covered &= interpolate(far - distance) >= 0
    divisor = interpolate(clip[..., 3])
    numerator = interpolate(clip[..., 2])
    covered &= (divisor > 0) & np.isfinite(divisor) & (np.abs(numerator) <= divisor)
    ndc = np.divide(numerator, divisor, out=np.full_like(divisor, np.inf), where=covered)
    return np.min(ndc, axis=-2)


def shadow_depth_pass(tri_vert, light_view, light_projection, near, far, valid, height, width, *, light_valid=True):
    """Rasterize two-sided world triangles (E,T,3,3) in their float32/64 dtype.

    View (affine, looking down -Z) and projection are (E,L,4,4) column
    transforms; either may omit E. Boolean valid broadcasts to (E,T);
    light_valid and axial clipping distances broadcast to (E,L).
    Require 0 <= near < far, finite inputs and near-to-far NDC Z in [-1,1].
    Pixel centers sample +Y up, row zero at the top. Edges and clipping
    planes are inclusive. Return (E,L,H,W) depth in [0,1] and hit bits;
    clear texels store 1 with valid=False, unlike a hit at the far plane.
    """
    if tri_vert.ndim != 4 or tri_vert.shape[-2:] != (3, 3):
        raise ValueError('expected (E,T,3,3) world triangles')
    dtype = tri_vert.dtype
    valid, light_valid = np.asarray(valid), np.asarray(light_valid)
    if dtype not in (np.float32, np.float64) or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 or float64 triangles and boolean masks')
    if any(not isinstance(size, (int, np.integer)) or size <= 0 for size in (height, width)):
        raise ValueError('expected positive integer map dimensions')
    nenv, ntri = tri_vert.shape[:2]
    view, projection = np.asarray(light_view, dtype), np.asarray(light_projection, dtype)
    if view.ndim not in (3, 4) or view.shape[-2:] != (4, 4):
        raise ValueError('expected one 4x4 view per light')
    nlight = view.shape[-3]
    if projection.ndim not in (3, 4) or projection.shape[-3:] != (nlight, 4, 4):
        raise ValueError('expected one 4x4 projection per light')
    lights = (nenv, nlight)
    view = np.broadcast_to(view, (*lights, 4, 4))
    projection = np.broadcast_to(projection, view.shape)
    near = np.broadcast_to(np.asarray(near, dtype), lights)
    far = np.broadcast_to(np.asarray(far, dtype), lights)
    enabled = np.broadcast_to(light_valid, lights) & (near >= 0) & (near < far) & np.isfinite(far)
    enabled &= np.isfinite(view).all(axis=(-2, -1)) & np.isfinite(projection).all(axis=(-2, -1))
    active = enabled[..., None] & np.broadcast_to(valid, (nenv, ntri))[:, None, :]
    cols = (2 * np.arange(width, dtype=dtype) + 1 - width) / width
    rows = (height - 1 - 2 * np.arange(height, dtype=dtype)) / height
    pixels = np.stack((*np.meshgrid(cols, rows), np.ones((height, width), dtype))).reshape(3, -1)
    closest = np.full((*lights, height * width), np.inf, dtype)
    block = max(1, 2**20 // max(1, closest.size))
    with np.errstate(invalid='ignore', over='ignore'):
        for start in range(0, ntri, block):
            span = slice(start, start + block)
            world = tri_vert[:, span]
            local = np.einsum('elij,etvj->eltvi', view[..., :3, :3], world) + view[..., None, None, :3, 3]
            clip = np.einsum('elij,eltvj->eltvi', projection[..., :3], local) + projection[..., None, None, :, 3]
            hit = _rasterize(clip, -local[..., 2], near[..., None, None], far[..., None, None],
                             active[..., span], pixels)
            np.minimum(closest, hit, out=closest)
    closest = closest.reshape(*lights, height, width)
    return ShadowDepth((1 + np.minimum(closest, 1)) * 0.5, np.isfinite(closest))
