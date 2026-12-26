"""Two-sided convection on moving cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothForcedConvection(NamedTuple):
    area: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    relative_wind: np.ndarray
    speed: np.ndarray
    coefficient: np.ndarray
    side_power: np.ndarray
    node_power: np.ndarray
    fixed_power: np.ndarray
    temperature: np.ndarray
    air_heat: np.ndarray
    thermostat_heat: np.ndarray


def cloth_forced_convection(
    position: np.ndarray, velocity: np.ndarray, faces: np.ndarray, temperature: np.ndarray,
    heat_capacity, wind, ambient, still_coeff, speed_coeff, dt, fixed=False,
) -> ClothForcedConvection:
    """Advance (E,V) temperatures on (E,V,3) states and integer (F,3) faces.

    Each side uses the entire current area (E,F), not its wind projection.
    Side fields broadcast to (E,F,2), wind adds a trailing xyz axis. Side 0
    faces the winding normal, side 1 its opposite; swap side inputs when
    reversing winding to preserve world conditions. Zero area masks both.

    h = still_coeff + speed_coeff * |wind - centroid velocity|. Set both
    coefficients to zero for insulation. Integrate h*(ambient - T) against
    each linear shape function using the triangle mass matrix A*(I+11')/12.
    Side and node powers are positive into cloth, before fixed_power reactions.
    Capacity and fixed broadcast to (E,V); explicit Euler uses dt (E,).
    air_heat (E,2) and thermostat_heat (E,) are gains of the reservoirs in J.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected node states (env, vertex, 3)')
    if temperature.shape != position.shape[:2]:
        raise ValueError('expected temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    side_shape = (len(position), len(faces), 2)
    capacity = field(heat_capacity, temperature.shape)
    dt = field(dt, (len(position),))
    if np.shape(wind)[-1:] != (3,):
        raise ValueError('expected xyz wind')
    wind = field(wind, side_shape + (3,))
    ambient = field(ambient, side_shape)
    still = field(still_coeff, side_shape)
    slope = field(speed_coeff, side_shape)
    if not all(np.isfinite(value).all() for value in (
        position, velocity, temperature, capacity, dt, wind, ambient, still, slope,
    )):
        raise ValueError('expected finite inputs')
    if np.any(capacity < 0) or np.any((capacity == 0) & ~fixed):
        raise ValueError('expected positive free capacity and nonnegative fixed capacity')
    if np.any(dt < 0) or np.any(still < 0) or np.any(slope < 0):
        raise ValueError('expected nonnegative dt and transfer coefficients')

    origin, first, second = np.moveaxis(position[:, faces], 2, 0)
    cross = np.cross(first - origin, second - origin)
    area = np.hypot.reduce(cross, axis=-1) / 2
    valid = area > 0
    normal = np.divide(cross, 2 * area[..., None], out=np.zeros_like(cross), where=valid[..., None])
    relative = (wind[..., None, :] - velocity[:, faces][:, :, None]).mean(axis=-2)
    relative = np.where(valid[..., None, None], relative, 0)
    speed = np.hypot.reduce(relative, axis=-1)
    coefficient = np.where(valid[..., None], still + slope * speed, 0)
    delta = ambient[..., None] - temperature[:, faces][:, :, None]
    weighted = delta + delta.sum(axis=-1, keepdims=True)
    corner = (area[..., None] * coefficient)[..., None] * weighted / 12
    side_power = corner.sum(axis=-1)
    node_power = np.zeros_like(temperature)
    np.add.at(node_power, (slice(None), faces), corner.sum(axis=2))
    fixed_power = np.where(fixed, -node_power, 0)
    updated = temperature.copy()
    heat = dt[:, None] * node_power
    free = ~fixed & (heat != 0)
    updated[free] += heat[free] / capacity[free]
    air_heat = -dt[:, None] * side_power.sum(axis=1)
    thermostat_heat = -dt * fixed_power.sum(axis=1)
    return ClothForcedConvection(
        area, normal, valid, relative, speed, coefficient, side_power, node_power,
        fixed_power, updated, air_heat, thermostat_heat,
    )
