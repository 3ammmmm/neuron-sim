"""Pressure-driven heat transport across porous cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothPorousHeat(NamedTuple):
    area: np.ndarray
    valid: np.ndarray
    pressure_jump: np.ndarray
    flux: np.ndarray
    direction: np.ndarray
    face_temperature: np.ndarray
    inlet_temperature: np.ndarray
    outlet_temperature: np.ndarray
    face_heat: np.ndarray
    fluid_heat_minus: np.ndarray
    fluid_heat_plus: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


def cloth_porous_heat(
    position: np.ndarray, faces: np.ndarray, temperature: np.ndarray, heat_capacity,
    pressure_minus, pressure_plus, temperature_minus, temperature_plus,
    porosity, impedance, volumetric_heat_capacity, effectiveness, dt, active=True,
) -> ClothPorousHeat:
    """Advance (E,V) node temperatures on current (E,V,3) positions and shared (F,3) faces.

    Face parameters broadcast to (E,F), node capacities (J/K) to (E,V), dt to (E,).
    Positive flux (m³/s) follows winding from minus to plus. The fluid approaches
    the old face mean by a fraction effectiveness, with capacity in J/(m³ K).
    Heat entries are gains in J: the upstream reservoir loses inlet enthalpy,
    downstream gains outlet enthalpy, both relative to the same temperature zero.
    Direction 0 means no stream: both stream temperatures and all transfers vanish.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    active = np.broadcast_to(active, (len(position), len(faces)))
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    capacity = np.broadcast_to(np.asarray(heat_capacity, dtype=dtype), temperature.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))
    if not np.all(np.isfinite(capacity) & (capacity > 0)) or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite positive node capacities and nonnegative time steps')

    points = np.where(active[..., None, None], position[:, faces], 0)
    origin, first, second = np.moveaxis(points, 2, 0)
    area = np.hypot.reduce(np.cross(first - origin, second - origin), axis=-1) / 2
    valid = active & (area > 0)

    def field(value, fill=0):
        return np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), area.shape), fill)

    porosity = field(porosity)
    impedance = field(impedance, 1)
    fluid_capacity = field(volumetric_heat_capacity, 1)
    effectiveness = field(effectiveness)
    if not np.all((porosity >= 0) & (porosity <= 1) & (effectiveness >= 0) & (effectiveness <= 1)):
        raise ValueError('expected porosity and effectiveness in [0,1]')
    if not np.all((impedance > 0) & np.isfinite(impedance) & (fluid_capacity > 0) & np.isfinite(fluid_capacity)):
        raise ValueError('expected finite positive impedance and volumetric heat capacity')

    jump = field(pressure_minus) - field(pressure_plus)
    flux = area * porosity * jump / impedance
    direction = np.sign(flux).astype(np.int8)
    forward = direction > 0
    reverse = direction < 0
    inlet = np.where(forward, field(temperature_minus), np.where(reverse, field(temperature_plus), 0))
    corners = np.where(valid[..., None], temperature[:, faces], 0)
    face_temperature = corners.mean(axis=-1)
    drop = np.where(direction != 0, effectiveness * (inlet[..., None] - corners).mean(axis=-1), 0)
    outlet = inlet - drop
    transported = np.abs(flux) * dt[:, None] * fluid_capacity
    face_heat = transported * drop
    minus = transported * np.where(forward, -inlet, outlet)
    plus = transported * np.where(reverse, -inlet, outlet)
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), faces), face_heat[..., None] / 3)
    updated = temperature.copy()
    changed = node_heat != 0
    updated[changed] += node_heat[changed] / capacity[changed]
    return ClothPorousHeat(area, valid, jump, flux, direction, face_temperature, inlet, outlet,
                           face_heat, minus, plus, node_heat, updated)
