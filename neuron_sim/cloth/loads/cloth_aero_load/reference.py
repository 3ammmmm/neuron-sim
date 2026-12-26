"""Two-sided aerodynamic loading of moving cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothAeroLoad(NamedTuple):
    area: np.ndarray
    normal: np.ndarray
    relative_wind: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def cloth_aero_load(
    position: np.ndarray, velocity: np.ndarray, faces: np.ndarray, wind,
    density, normal_coeff, tangent_coeff, active=True,
) -> ClothAeroLoad:
    """Load faces (F, 3) on matching float32/64 node states (E, V, 3).

    Wind is world velocity (3,), (E, 3) or (E, F, 3). Density, normal
    and tangent coefficients and boolean activity broadcast to (E, F).
    With u = wind minus centroid velocity, s = u dot n, t = u - s*n,
    face_force = density * area / 2 * (Cn * s * abs(s) * n + Ct * |t| * t).
    Reversing winding flips both n and s. Each corner receives one third.

    Face scalars have shape (E, F), vectors (E, F, 3); node_force follows
    position order. Inactive or zero-area faces return false and zeros.
    All indices, including inactive ones, must be in range.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected node states (env, vertex, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 node states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    shape = (len(position), len(faces))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    wind = np.asarray(wind, dtype=dtype)
    if wind.ndim == 2:
        wind = wind[:, None, :]
    if wind.shape[-1:] != (3,):
        raise ValueError('expected xyz wind')
    wind = np.broadcast_to(wind, shape + (3,))

    points = np.where(active[..., None, None], position[:, faces], 0)
    start, first, second = np.moveaxis(points, 2, 0)
    cross = np.cross(first - start, second - start)
    area = 0.5 * np.hypot.reduce(cross, axis=-1)
    valid = active & (area > 0)
    normal = np.divide(cross, 2 * area[..., None], out=np.zeros_like(cross), where=valid[..., None])
    speeds = np.where(valid[..., None, None], velocity[:, faces], 0)
    relative = (np.where(valid[..., None], wind, 0)[..., None, :] - speeds).mean(axis=2)
    speed = np.sum(relative * normal, axis=-1)
    tangent = relative - speed[..., None] * normal

    def parameter(value):
        return np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), shape), 0)

    pressure = parameter(normal_coeff) * speed * np.abs(speed)
    drag = parameter(tangent_coeff) * np.hypot.reduce(tangent, axis=-1)
    force = (0.5 * parameter(density) * area)[..., None] * (
        pressure[..., None] * normal + drag[..., None] * tangent
    )
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), force[:, :, None, :] / 3)
    return ClothAeroLoad(area, normal, relative, force, node_force, valid)
