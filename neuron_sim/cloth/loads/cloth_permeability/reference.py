"""Signed volume flow and residual loading of moving porous triangles."""

from typing import NamedTuple

import numpy as np


class ClothPermeability(NamedTuple):
    area: np.ndarray
    normal: np.ndarray
    face_velocity: np.ndarray
    pressure_jump: np.ndarray
    flux: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def cloth_permeability(
    position: np.ndarray, velocity: np.ndarray, faces: np.ndarray,
    pressure_minus, pressure_plus, flow_minus, flow_plus, porosity, impedance,
    fixed=False, active=True,
) -> ClothPermeability:
    """Apply a linear screen law to (E,V,3) states and shared (F,3) faces.

    Winding points from minus to plus. Pressures, open fraction phi in [0,1],
    positive impedance Z (Pa s/m) and active broadcast to (E,F); world flow
    velocities to (E,F,3), fixed to (E,V). For mean flow relative to the
    centroid with normal speed s, the driving pressure is D = p- - p+ + Z*s.
    Flux is signed volume per time A*phi*D/Z; face force is A*(1-phi)*D*n.
    Node forces include fixed nodes; reaction cancels their applied share.
    Inactive and collapsed faces have valid=False and zero outputs.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node states (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    shape = (len(position), len(faces))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')

    points = np.where(active[..., None, None], position[:, faces], 0)
    origin, first, second = np.moveaxis(points, 2, 0)
    cross = np.cross(first - origin, second - origin)
    area = 0.5 * np.hypot.reduce(cross, axis=-1)
    valid = active & (area > 0)
    normal = np.divide(cross, 2 * area[..., None], out=np.zeros_like(cross), where=valid[..., None])
    face_velocity = np.where(valid[..., None, None], velocity[:, faces], 0).mean(axis=2)

    def scalar(value, fill=0):
        return np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), shape), fill)

    def flow(value):
        return np.where(valid[..., None], np.broadcast_to(np.asarray(value, dtype=dtype), normal.shape), 0)

    porosity = scalar(porosity)
    impedance = scalar(impedance, 1)
    if not np.all((porosity >= 0) & (porosity <= 1) & (impedance > 0) & np.isfinite(impedance)):
        raise ValueError('expected porosity in [0,1] and finite positive impedance')
    pressure_jump = scalar(pressure_minus) - scalar(pressure_plus)
    relative = 0.5 * (flow(flow_minus) + flow(flow_plus)) - face_velocity
    drive = pressure_jump + impedance * np.sum(relative * normal, axis=-1)
    flux = area * porosity * drive / impedance
    face_force = (area * (1 - porosity) * drive)[..., None] * normal
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force[:, :, None, :] / 3)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothPermeability(area, normal, face_velocity, pressure_jump, flux, face_force, node_force, reaction, valid)
