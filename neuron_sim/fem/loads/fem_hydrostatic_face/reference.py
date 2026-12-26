"""Hydrostatic loads on oriented current FEM boundary triangles."""

from typing import NamedTuple

import numpy as np


class FemHydrostaticFace(NamedTuple):
    wet_area: np.ndarray
    pressure_center: np.ndarray
    external_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray
    reaction_force: np.ndarray
    reaction_moment: np.ndarray


def _clip(depth, basis):
    """Keep the wet half-plane in original shape coordinates."""
    polygon = []
    for end in range(3):
        start = end - 1
        left, right = depth[start], depth[end]
        if left < 0 < right or right < 0 < left:
            weights = (right * basis[start] - left * basis[end]) / (right - left)
            polygon.append((weights, 0))
        if right >= 0:
            polygon.append((basis[end], right))
    return polygon


def fem_hydrostatic_face(faces, position, plane_point, plane_normal, density, gravity) -> FemHydrostaticFace:
    """Integrate inward pressure on faces (face, 3) in position (env, node, 3).

    Plane point and dry-side normal broadcast to (env, 3); density and
    gravity magnitude broadcast to (env,). Depth is positive below the
    plane. Only strict immersion counts: point/edge contact alone and
    coplanar faces have zero wet area. Zero load gives a zero center.
    Area and center are per face, external_force per node, and totals and
    opposite fluid reactions per environment, about the world origin.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face node index out of bounds')
    nenv = len(position)
    point = np.broadcast_to(np.asarray(plane_point, dtype=dtype), (nenv, 3))
    normal = np.broadcast_to(np.asarray(plane_normal, dtype=dtype), (nenv, 3))
    rho = np.broadcast_to(np.asarray(density, dtype=dtype), (nenv,))
    acceleration = np.broadcast_to(np.asarray(gravity, dtype=dtype), (nenv,))
    if not all(np.isfinite(field).all() for field in (position, point, normal, rho, acceleration)):
        raise ValueError('expected finite inputs')
    length = np.linalg.norm(normal, axis=1)
    if np.any(length == 0) or np.any(rho < 0) or np.any(acceleration < 0):
        raise ValueError('expected nonzero normal and nonnegative density and gravity')

    triangles = position[:, faces]
    depth = np.sum((point[:, None, None] - triangles) * normal[:, None, None], axis=-1) / length[:, None, None]
    first, second, third = np.moveaxis(triangles, 2, 0)
    area_vector = np.cross(second - first, third - first) / 2
    area = np.linalg.norm(area_vector, axis=-1)
    wet_area = np.zeros_like(area)
    pressure_center = np.zeros_like(area_vector)
    external_force = np.zeros_like(position)
    basis = np.eye(3, dtype=dtype)
    for env, face in zip(*np.nonzero((area > 0) & (depth.max(axis=-1) > 0)), strict=True):
        polygon = _clip(depth[env, face], basis)
        load = np.zeros(3, dtype=dtype)
        for corner in range(1, len(polygon) - 1):
            piece = (polygon[0], polygon[corner], polygon[corner + 1])
            shape = np.stack([vertex[0] for vertex in piece])
            heights = np.array([vertex[1] for vertex in piece], dtype=dtype)
            fraction = abs(shape[0] @ np.cross(shape[1], shape[2]))
            wet_area[env, face] += area[env, face] * fraction
            load += fraction * ((heights.sum() + heights) @ shape) / 12
        load *= rho[env] * acceleration[env]
        if load.sum() > 0:
            pressure_center[env, face] = (load / load.sum()) @ triangles[env, face]
            external_force[env, faces[face]] -= load[:, None] * area_vector[env, face]

    force = external_force.sum(axis=1)
    moment = np.cross(position, external_force).sum(axis=1)
    return FemHydrostaticFace(wet_area, pressure_center, external_force, force, moment, -force, -moment)
