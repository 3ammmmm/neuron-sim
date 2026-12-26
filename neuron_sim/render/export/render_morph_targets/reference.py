"""Sparse bind-space morph targets for external renderers."""

from typing import NamedTuple

import numpy as np


class RenderMorphTargets(NamedTuple):
    position: np.ndarray
    normal: np.ndarray
    local_aabb: np.ndarray


def render_morph_targets(position, normal, targetid, vertid, dpos, weight, dnormal=None) -> RenderMorphTargets:
    """Blend shared (V,3) bind arrays with signed, unnormalized weight (E,I,T).

    Each row of dpos and optional dnormal (S,3) contributes to the zero-based
    (targetid, vertid) pair (S,). Repeated pairs add. Use zero rows for targets
    without normal deltas. Ignore out-of-range pairs, rows with nonfinite
    deltas and individual nonfinite weights. Floats share float32 or float64.

    Return position and normal (E,I,V,3) for render_skinning.deform per [env,
    instance]. Normalize only after blending, keeping zero directions zero.
    local_aabb (E,I,6) holds center and half-size, or zeros for an empty mesh.
    """
    if position.ndim != 2 or position.shape[1] != 3 or normal.shape != position.shape:
        raise ValueError('expected position and normal (V,3)')
    if weight.ndim != 3:
        raise ValueError('expected weight (E,I,T)')
    if (targetid.ndim != 1 or vertid.shape != targetid.shape
            or targetid.dtype.kind not in 'iu' or vertid.dtype.kind not in 'iu'):
        raise ValueError('expected integer targetid and vertid (S,)')
    if dpos.shape != (targetid.size, 3) or (dnormal is not None and dnormal.shape != dpos.shape):
        raise ValueError('expected dpos and optional dnormal (S,3)')
    arrays = normal, dpos, weight, dnormal
    if position.dtype not in (np.float32, np.float64) or any(
        array.dtype != position.dtype for array in arrays if array is not None
    ):
        raise TypeError('mesh, deltas and weight must share float32 or float64 dtype')
    if not np.isfinite(position).all() or not np.isfinite(normal).all():
        raise ValueError('bind mesh must be finite')

    valid = (targetid >= 0) & (targetid < weight.shape[2]) & (vertid >= 0) & (vertid < len(position))
    valid &= np.isfinite(dpos).all(axis=1)
    if dnormal is not None:
        valid &= np.isfinite(dnormal).all(axis=1)
    coeff = np.where(np.isfinite(weight), weight, 0)[..., targetid[valid], None]
    index = (slice(None), slice(None), vertid[valid])
    shape = (*weight.shape[:2], *position.shape)
    points = np.broadcast_to(position, shape).copy()
    directions = np.broadcast_to(normal, shape).copy()
    np.add.at(points, index, coeff * dpos[valid])
    if dnormal is not None:
        np.add.at(directions, index, coeff * dnormal[valid])

    scale = np.abs(directions).max(axis=-1, keepdims=True)
    np.divide(directions, scale, out=directions, where=scale > 0)
    length = np.linalg.norm(directions, axis=-1, keepdims=True)
    np.divide(directions, length, out=directions, where=length > 0)

    bounds = np.zeros((*weight.shape[:2], 6), dtype=position.dtype)
    if len(position):
        lower, upper = points.min(axis=2), points.max(axis=2)
        bounds[..., :3] = lower * 0.5 + upper * 0.5
        bounds[..., 3:] = upper * 0.5 - lower * 0.5
    return RenderMorphTargets(points, directions, bounds)
