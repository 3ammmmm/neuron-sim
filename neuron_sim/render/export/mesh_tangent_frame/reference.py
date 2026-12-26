"""World-space tangent frames for indexed, deforming meshes."""

from typing import NamedTuple

import numpy as np


class MeshTangentFrame(NamedTuple):
    tangent: np.ndarray
    handedness: np.ndarray
    valid: np.ndarray


def _scale(vector):
    size = np.max(np.abs(vector), axis=-1, keepdims=True)
    return np.where(size > 0, size, 1)


def _unit(vector):
    scaled = vector / _scale(vector)
    length = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(length > 0, length, 1)


def mesh_tangent_frame(position, normal, tri, uv, owner):
    """Return per-corner tangent (E,T,3,3), sign and validity (E,T,3).

    World positions and normals are (E,V,3). Static integer tri and owner
    are (T,3): vertex indices and arbitrary nonnegative smoothing labels.
    UV pairs are (T,3,2) or (E,T,3,2). Split labels at texture seams;
    opposite orientations are always separated, even within one label.

    Sum raw dP/du and dP/dv once per participating corner, then project
    onto each corner's normal plane. B = handedness * cross(unit(N), T).
    Singular faces, unusable normals and collapsed sums return zeros and
    False; an invalid corner cannot inherit a frame from its neighbours.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or normal.shape != position.shape:
        raise ValueError('expected positions and normals of shape (E,V,3)')
    if position.dtype not in (np.float32, np.float64) or not position.dtype == normal.dtype == uv.dtype:
        raise TypeError('expected matching float32 or float64 arrays')
    if tri.ndim != 2 or tri.shape[1] != 3 or owner.shape != tri.shape:
        raise ValueError('expected triangle indices and owners of shape (T,3)')
    if tri.dtype.kind not in 'iu' or owner.dtype.kind not in 'iu':
        raise TypeError('expected integer indices and owners')
    if np.any(tri < 0) or np.any(tri >= position.shape[1]) or np.any(owner < 0):
        raise ValueError('invalid vertex index or negative owner')
    count = len(position)
    if uv.shape not in (tri.shape + (2,), (count,) + tri.shape + (2,)):
        raise ValueError('expected one UV pair per corner')

    points = position[:, tri]
    finite = np.isfinite(points).all(axis=(-2, -1)) & np.isfinite(uv).all(axis=(-2, -1))
    points = np.where(finite[..., None, None], points, 0)
    coords = np.where(finite[..., None, None], uv, 0)
    edges = points[..., 1:, :] - points[..., :1, :]
    delta = coords[..., 1:, :] - coords[..., :1, :]
    directions = edges / _scale(edges)
    area = np.cross(directions[..., 0, :], directions[..., 1, :])
    scale = _scale(delta)
    first, second = np.moveaxis(delta / scale, -2, 0)
    det = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    eps = np.finfo(position.dtype).eps
    regular = np.abs(det) > eps
    adjugate = np.stack((second[..., 1], -first[..., 1], -second[..., 0], first[..., 0]), axis=-1)
    rhs = np.divide(edges, scale, out=np.zeros_like(edges), where=regular[..., None, None])
    gradients = (adjugate.reshape(delta.shape) @ rhs) / np.where(regular, det, 1)[..., None, None]

    normals = normal[:, tri]
    axis = _unit(np.where(np.isfinite(normals).all(axis=-1, keepdims=True), normals, 0))
    facing = np.sum(area[..., None, :] * axis, axis=-1)
    active = regular[..., None] & (np.abs(facing) > eps)
    mirrored = (facing < 0) != (det[..., None] < 0)
    labels, index = np.unique(owner, return_inverse=True)
    group = 2 * index.reshape(owner.shape) + mirrored
    slot = (np.arange(count)[:, None, None], group)
    sums = np.zeros((count, 2 * len(labels), 2, 3), dtype=position.dtype)
    np.add.at(sums, slot, np.where(active[..., None, None], gradients[..., None, :, :], 0))
    along_u, along_v = np.moveaxis(sums[slot], -2, 0)
    perpendicular = np.cross(axis, _unit(along_u))
    orientation = np.sum(perpendicular * _unit(along_v), axis=-1)
    valid = active & (np.abs(orientation) > eps)
    tangent = _unit(np.cross(perpendicular, axis))
    return MeshTangentFrame(np.where(valid[..., None], tangent, 0), np.where(valid, np.sign(orientation), 0), valid)
