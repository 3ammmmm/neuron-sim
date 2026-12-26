"""Two-sided grey-body radiation on linear cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothRadiativeHeat(NamedTuple):
    valid: np.ndarray
    area: np.ndarray
    side_power: np.ndarray
    corner_power: np.ndarray
    node_heat: np.ndarray
    external_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


def cloth_radiative_heat(
    position: np.ndarray, faces: np.ndarray, temperature: np.ndarray, emissivity,
    radiation_temperature, heat_capacity, dt, fixed=False,
) -> ClothRadiativeHeat:
    """Advance (E,V) kelvin temperatures using current (E,V,3) positions in m.

    For triangles (F,3), side 0 faces the ordered cross product, side 1
    the opposite direction. Emissivity and effective blackbody environment
    temperature (K) broadcast to (E,F,2); reorder both when reversing winding
    to retain the same physical sides. Zero edges or angle sine <= eps at
    corner 0 give zero area and exchange. Nonfinite inputs are rejected.

    side_power (E,F,2) and corner_power (E,F,3) are positive inward (W).
    external_heat (E,F,2) is the opposite change in the surroundings (J).
    node_heat (E,V) includes all incident energy over scalar dt (s). Fixed
    or zero-capacity nodes retain their old temperature and pass their share
    to boundary_heat (E,V), positive into the reservoir. Capacity (J/K) and
    fixed broadcast to (E,V). Reject explicit steps below absolute zero.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 positions and temperatures')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if not np.all(np.isfinite(position)):
        raise ValueError('expected finite positions')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def nonnegative(value, shape):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative thermal inputs')
        return field

    sides = (len(position), len(faces), 2)
    ambient = nonnegative(radiation_temperature, sides)
    emissivity = nonnegative(emissivity, sides)
    if np.any(emissivity > 1):
        raise ValueError('emissivity must not exceed one')
    capacity = nonnegative(heat_capacity, temperature.shape)
    temperature = nonnegative(temperature, temperature.shape)
    dt = nonnegative(dt, ())

    vertices = position[:, faces]
    first = vertices[:, :, 1] - vertices[:, :, 0]
    second = vertices[:, :, 2] - vertices[:, :, 0]
    twice_area = np.linalg.norm(np.cross(first, second), axis=-1)
    scale = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    valid = twice_area > np.finfo(dtype).eps * scale
    area = np.where(valid, 0.5 * twice_area, 0)

    shape, weights = _degree_five_rule(dtype)
    local = temperature[:, faces]
    sample = local[..., :1] + (local[..., 1:] - local[..., :1]) @ shape[:, 1:].T
    sample = sample[..., None]
    difference = (ambient[..., None, :] - sample) * (ambient[..., None, :] + sample)
    difference *= ambient[..., None, :]**2 + sample**2
    flux = (5.670374419e-8 * area[..., None] * emissivity)[..., None, :] * difference
    weighted = flux * weights[:, None]
    side_power = weighted.sum(axis=2)
    corner_power = weighted.sum(axis=3) @ shape
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), faces), corner_power * dt)
    held = fixed | (capacity == 0)
    boundary_heat = np.where(held, node_heat, 0)
    updated = temperature + np.divide(node_heat, capacity, out=np.zeros_like(node_heat), where=~held)
    if not np.all(np.isfinite(updated) & (updated >= 0)):
        raise ValueError('invalid absolute temperature after radiation step')
    return ClothRadiativeHeat(
        valid, area, side_power, corner_power, node_heat, -dt * side_power, boundary_heat, updated,
    )


def _degree_five_rule(dtype):
    """Seven barycentric points, exact for N_i times a linear temperature to power four."""
    points = [[1 / 3] * 3]
    weights = [9 / 40]
    for sign in (-1, 1):
        root = sign * 15**0.5
        repeated = (6 + root) / 21
        for corner in range(3):
            point = [repeated] * 3
            point[corner] = 1 - 2 * repeated
            points.append(point)
            weights.append((155 + root) / 1200)
    return np.asarray(points, dtype=dtype), np.asarray(weights, dtype=dtype)
