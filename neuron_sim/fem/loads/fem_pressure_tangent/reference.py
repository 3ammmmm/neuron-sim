"""Follower pressure and its directional derivative on oriented triangles."""

from typing import NamedTuple

import numpy as np


class FemPressureTangent(NamedTuple):
    area_vector: np.ndarray
    delta_area_vector: np.ndarray
    external_force: np.ndarray
    action: np.ndarray


def fem_pressure_tangent(faces, position, direction, pressure, delta_pressure=0) -> FemPressureTangent:
    """Load oriented faces (face, 3) using current coordinates and directions (env, node, 3).

    Both pressure fields broadcast to (env, face). Positive pressure acts
    against the winding normal. The first two outputs are per face; the
    last two are assembled nodal forces and their derivative, including
    supports. At zero area the oriented vector can still have a derivative.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or direction.shape != position.shape:
        raise ValueError('expected matching position and direction (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or direction.dtype != dtype:
        raise TypeError('position and direction must share a float32 or float64 dtype')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face node index out of bounds')
    shape = (len(position), len(faces))
    pressure = np.broadcast_to(np.asarray(pressure, dtype=dtype), shape)[..., None]
    delta_pressure = np.broadcast_to(np.asarray(delta_pressure, dtype=dtype), shape)[..., None]

    def edges(field):
        first, second, third = field[:, faces].transpose(2, 0, 1, 3)
        return second - first, third - first

    edge1, edge2 = edges(position)
    delta1, delta2 = edges(direction)
    area = np.cross(edge1, edge2) / 2
    delta_area = (np.cross(delta1, edge2) + np.cross(edge1, delta2)) / 2

    def assemble(load):
        nodal = np.zeros_like(position)
        np.add.at(nodal, (slice(None), faces), load[:, :, None, :] / 3)
        return nodal

    force = assemble(-pressure * area)
    action = assemble(-pressure * delta_area - delta_pressure * area)
    return FemPressureTangent(area, delta_area, force, action)
