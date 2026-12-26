"""Rigid joint palettes and linear blend skinning for external renderers."""

from typing import NamedTuple

import numpy as np


class RenderSkinning(NamedTuple):
    palette: np.ndarray
    position: np.ndarray
    normal: np.ndarray
    world_aabb: np.ndarray


def deform(xpos, xmat, bodyid, inverse_bind, position, normal, jointid, weight) -> RenderSkinning:
    """Skin a shared bind mesh with column-vector rigid transforms.

    xpos (E,B,3) and xmat (E,B,3,3) give current body poses. bodyid (J,)
    maps joints to bodies. inverse_bind (J,4,4) maps bind coordinates to
    joint space. Both rotations are assumed orthogonal. All floating arrays
    share float32 or float64 precision.

    For bind position and normal (V,3), jointid and weight (V,K) specify
    additive influences, including repeated joints. Ignore out-of-range
    joint indices and nonpositive or nonfinite weights. Normalize per vertex;
    no usable weight means identity. Normalize normals after blending their
    rotated directions, leaving zero or cancelled directions zero.

    Return palette (E,J,4,4), position and normal (E,V,3), and world_aabb
    (E,6): center then half-size over all vertices, zero for an empty mesh.
    """
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xmat.shape != (*xpos.shape[:2], 3, 3):
        raise ValueError('expected xpos (E,B,3) and xmat (E,B,3,3)')
    nenv, nbody = xpos.shape[:2]
    if bodyid.ndim != 1 or bodyid.dtype.kind not in 'iu' or np.any((bodyid < 0) | (bodyid >= nbody)):
        raise ValueError('expected valid integer bodyid (J,)')
    if inverse_bind.shape != (bodyid.size, 4, 4) or not np.all(inverse_bind[:, 3] == (0, 0, 0, 1)):
        raise ValueError('expected affine inverse_bind (J,4,4)')
    if position.ndim != 2 or position.shape[1] != 3 or normal.shape != position.shape:
        raise ValueError('expected position and normal (V,3)')
    if (jointid.ndim != 2 or jointid.shape[0] != len(position) or jointid.dtype.kind not in 'iu'
            or weight.shape != jointid.shape):
        raise ValueError('expected integer jointid and matching weight (V,K)')
    inputs = xpos, xmat, inverse_bind, position, normal
    if xpos.dtype not in (np.float32, np.float64) or any(array.dtype != xpos.dtype for array in (*inputs, weight)):
        raise TypeError('poses, bind mesh and weights must share float32 or float64 dtype')
    if not all(np.isfinite(array).all() for array in inputs):
        raise ValueError('poses and bind mesh must be finite')

    current = np.zeros((nenv, bodyid.size, 4, 4), dtype=xpos.dtype)
    current[..., :3, :3] = xmat[:, bodyid]
    current[..., :3, 3] = xpos[:, bodyid]
    current[..., 3, 3] = 1
    palette = current @ inverse_bind

    usable = (jointid >= 0) & (jointid < bodyid.size) & np.isfinite(weight) & (weight > 0)
    coeff = np.where(usable, weight, 0)
    peak = coeff.max(axis=1, keepdims=True, initial=0)
    np.divide(coeff, peak, out=coeff, where=peak > 0)
    total = coeff.sum(axis=1, keepdims=True)

    blend = np.zeros((nenv, len(position), 3, 4), dtype=xpos.dtype)
    blend[:, total[:, 0] == 0] = np.eye(3, 4, dtype=xpos.dtype)
    for slot, active in enumerate(usable.T):
        joints = jointid[active, slot]
        blend[:, active] += palette[:, joints, :3] * coeff[active, slot, None, None]
    np.divide(blend, total[..., None], out=blend, where=total[..., None] > 0)

    linear = blend[..., :3]
    points = (linear @ position[..., None])[..., 0] + blend[..., 3]
    directions = (linear @ normal[..., None])[..., 0]
    scale = np.abs(directions).max(axis=-1, keepdims=True)
    np.divide(directions, scale, out=directions, where=scale > 0)
    length = np.linalg.norm(directions, axis=-1, keepdims=True)
    np.divide(directions, length, out=directions, where=length > 0)

    bounds = np.zeros((nenv, 6), dtype=xpos.dtype)
    if len(position):
        lower, upper = points.min(axis=1), points.max(axis=1)
        bounds[:, :3] = lower * 0.5 + upper * 0.5
        bounds[:, 3:] = upper * 0.5 - lower * 0.5
    return RenderSkinning(palette, points, directions, bounds)
