"""Triangle-list export of a deforming surface."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.export.mesh_tangent_frame.reference import mesh_tangent_frame


class DeformedSurfaceExport(NamedTuple):
    position: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray
    handedness: np.ndarray
    uv: np.ndarray
    node_id: np.ndarray
    face_valid: np.ndarray
    normal_valid: np.ndarray
    tangent_valid: np.ndarray


def _labels(*fields):
    keys = np.rec.fromarrays([field.ravel() for field in fields])
    return np.unique(keys, return_inverse=True)[1]


def deformed_surface_export(position, tri, smoothing_group, uv, seam):
    """Expand (E,V,3) nodes in static tri (T,3) order, one slot per corner.

    Integer smoothing_group (T,) or (T,3) partitions normals at each node.
    Integer seam (T,3), UV (T,3,2) and handedness further split tangents.
    Zero is an ordinary label. Texture seams alone do not crease geometry.

    Position, normal and tangent are (E,3*T,3), sign and vertex masks (E,3*T).
    B = handedness * cross(normal, tangent). Static uv and node_id are
    (3*T,2) and (3*T,). Invalid faces (E,T) retain slots but no frame.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (E,V,3)')
    if position.dtype not in (np.float32, np.float64) or uv.dtype != position.dtype:
        raise TypeError('position and uv must share float32 or float64 dtype')
    if tri.ndim != 2 or tri.shape[1] != 3 or seam.shape != tri.shape or uv.shape != tri.shape + (2,):
        raise ValueError('expected tri and seam (T,3), uv (T,3,2)')
    if smoothing_group.shape == (len(tri),):
        smoothing_group = np.broadcast_to(smoothing_group[:, None], tri.shape)
    if smoothing_group.shape != tri.shape:
        raise ValueError('expected smoothing_group (T,) or (T,3)')
    if any(field.dtype.kind not in 'iu' for field in (tri, smoothing_group, seam)):
        raise TypeError('indices and labels must be integers')
    if np.any(tri < 0) or np.any(tri >= position.shape[1]):
        raise ValueError('node index out of range')

    count = len(position)
    node_id = tri.flatten()
    vertices = np.ascontiguousarray(position[:, node_id])
    points = vertices.reshape(count, len(tri), 3, 3)
    finite = np.isfinite(points).all(axis=(-2, -1))
    first, second, third = np.moveaxis(np.where(finite[..., None, None], points, 0), 2, 0)
    area = np.cross(second - first, third - first)
    face_valid = np.any(area != 0, axis=-1) & np.isfinite(area).all(axis=-1)
    area[~face_valid] = 0

    smooth = _labels(tri, smoothing_group)
    sums = np.zeros((count, smooth.max(initial=-1) + 1, 3), dtype=position.dtype)
    np.add.at(sums, (slice(None), smooth.reshape(tri.shape)), area[:, :, None, :])
    scale = np.max(np.abs(sums), axis=-1, keepdims=True)
    sums /= np.where(scale > 0, scale, 1)
    length = np.linalg.norm(sums, axis=-1, keepdims=True)
    sums /= np.where(length > 0, length, 1)
    normal = np.ascontiguousarray(sums[:, smooth])
    normal[~face_valid.repeat(3, axis=1)] = 0
    normal_valid = np.any(normal != 0, axis=-1)

    owner = _labels(smooth, seam, uv[..., 0], uv[..., 1]).reshape(tri.shape)
    corners = np.arange(node_id.size).reshape(tri.shape)
    frame = mesh_tangent_frame(vertices, normal, corners, uv, owner)
    shape = (count, node_id.size)
    return DeformedSurfaceExport(
        vertices, normal, frame.tangent.reshape(vertices.shape), frame.handedness.reshape(shape),
        uv.reshape(-1, 2).copy(), node_id, face_valid, normal_valid, frame.valid.reshape(shape),
    )
