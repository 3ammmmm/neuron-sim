"""Current-frame geometry for external renderers."""

from typing import NamedTuple

import numpy as np


class RenderDeformedMesh(NamedTuple):
    position: np.ndarray
    normal: np.ndarray
    world_aabb: np.ndarray
    valid: np.ndarray
    face_valid: np.ndarray
    normal_valid: np.ndarray


def render_deformed_mesh(local, tri, transform, visible=None) -> RenderDeformedMesh:
    """Instance one deforming mesh per environment, preserving input order.

    local (E,V,3) and affine column transforms (E,I,3 or 4,4) share float32
    or float64 precision. tri (T,3) contains zero-based integer indices.
    Optional visible (E,I) is boolean. All outputs are C-contiguous.

    position and normal (E,I,V,3) are world coordinates and unit normals
    following transformed winding. world_aabb (E,I,6) stores center then
    half-size over all vertices, including isolated ones. valid (E,I) excludes
    hidden, empty, singular or nonfinite instances, whose outputs are zero.
    face_valid (E,I,T) excludes zero area; normal_valid (E,I,V) excludes
    zero area sums (including cancellation), with zero normals there.
    """
    if local.ndim != 3 or local.shape[-1] != 3:
        raise ValueError('expected local (E,V,3)')
    if transform.ndim != 4 or transform.shape[0] != len(local) or transform.shape[2:] not in ((3, 4), (4, 4)):
        raise ValueError('expected affine transform (E,I,3,4) or (E,I,4,4)')
    if local.dtype not in (np.float32, np.float64) or local.dtype != transform.dtype:
        raise TypeError('local and transform must share float32 or float64 dtype')
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu':
        raise ValueError('expected integer tri (T,3)')
    if np.any(tri < 0) or np.any(tri >= local.shape[1]):
        raise ValueError('triangle vertex out of range')

    valid = np.ascontiguousarray(np.isfinite(transform).all(axis=(-2, -1)))
    if visible is not None:
        if visible.shape != valid.shape or visible.dtype != np.bool_:
            raise ValueError('expected boolean visible (E,I)')
        valid &= visible
    if transform.shape[2] == 4:
        valid &= (transform[..., 3, :] == (0, 0, 0, 1)).all(axis=-1)
    valid &= np.isfinite(local).all(axis=(-2, -1))[:, None] & (local.shape[1] > 0)
    affine = np.where(valid[..., None, None], transform[..., :3, :], 0)
    linear = affine[..., :3]
    valid &= np.linalg.slogdet(linear)[0] != 0
    vertices = np.where(np.isfinite(local), local, 0)
    position = vertices[:, None] @ linear.swapaxes(-1, -2)
    position += affine[..., None, :, 3]
    valid &= np.isfinite(position).all(axis=(-2, -1))
    position[~valid] = 0
    bounds = np.zeros((*valid.shape, 6), dtype=local.dtype)
    if local.shape[1]:
        lower = position.min(axis=2)
        upper = position.max(axis=2)
        bounds[..., :3] = (lower + upper) * 0.5
        bounds[..., 3:] = (upper - lower) * 0.5

    first, second, third = (position[:, :, index] for index in tri.T)
    area = np.cross(second - first, third - first)
    face_valid = np.ascontiguousarray(np.any(area != 0, axis=-1))
    normal = np.zeros_like(position)
    for index in tri.T:
        np.add.at(normal, (slice(None), slice(None), index), area)
    scale = np.max(np.abs(normal), axis=-1)
    normal_valid = scale > 0
    normal /= np.where(normal_valid, scale, 1)[..., None]
    length = np.linalg.norm(normal, axis=-1)
    normal /= np.where(normal_valid, length, 1)[..., None]
    return RenderDeformedMesh(position, normal, bounds, valid, face_valid, normal_valid)
