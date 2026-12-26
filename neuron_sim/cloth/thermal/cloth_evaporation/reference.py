"""Two-sided evaporation with lumped water and sensible heat budgets."""

from typing import NamedTuple

import numpy as np


class ClothEvaporation(NamedTuple):
    area: np.ndarray
    requested_mass: np.ndarray
    flux: np.ndarray
    evaporated_mass: np.ndarray
    water_mass: np.ndarray
    temperature: np.ndarray
    fixed_heat: np.ndarray
    environment_water: np.ndarray
    environment_heat: np.ndarray


def cloth_evaporation(
    position, faces, water_mass, temperature, heat_capacity, humidity, transfer, latent_heat, dt, *,
    surface_humidity=1, minimum_temperature=0, fixed=False, active=True,
) -> ClothEvaporation:
    """Advance (E,V) water and temperature on current (E,V,3) positions.

    Shared faces (F,3) have active mask (E,F). Ambient humidity and transfer
    broadcast to (E,F,2), minus then plus along the winding normal. Per side,
    request (kg) = area * dt * transfer * max(surface_humidity - humidity, 0).
    Surface humidity (E,F) is prescribed at the current cloth temperature.
    Each corner requests one third; each node rations all incident requests
    proportionally. Flux (E,F,2) is actual kg/s, zero for a zero step.

    Heat capacity (J/K), temperature floor and fixed mask broadcast to (E,V);
    latent heat (J/kg) and dt (s) to (E,). A thermostat supplies fixed_heat
    (E,V) instead of cooling fixed nodes. Environment increments (E,2) count
    positive vapor mass and latent energy received, before thermostat costs.
    """
    nodes = position.shape[:2]
    if position.ndim != 3 or position.shape[-1] != 3 or water_mass.shape != nodes or temperature.shape != nodes:
        raise ValueError('expected positions (env, vertex, 3) and node states (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or water_mass.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= nodes[1]):
        raise IndexError('face vertex out of bounds')
    face_shape = (nodes[0], len(faces))
    active = np.broadcast_to(active, face_shape)
    fixed = np.broadcast_to(fixed, nodes)
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    capacity = field(heat_capacity, nodes)
    floor = field(minimum_temperature, nodes)
    latent = field(latent_heat, nodes[:1])[:, None]
    step = field(dt, nodes[:1])[:, None]
    if not all(np.isfinite(value).all() for value in (water_mass, temperature, capacity, floor, latent, step)):
        raise ValueError('expected finite node states and thermal parameters')
    if np.any(water_mass < 0) or np.any(capacity < 0) or np.any(latent <= 0) or np.any(step < 0):
        raise ValueError('expected nonnegative water, capacity and dt, positive latent heat')

    points = np.where(active[..., None, None], position[:, faces], 0)
    origin, first, second = np.moveaxis(points, 2, 0)
    area = 0.5 * np.hypot.reduce(np.cross(first - origin, second - origin), axis=-1)
    valid = area > 0
    surface = np.where(valid, field(surface_humidity, face_shape), 0)
    ambient = np.where(valid[..., None], field(humidity, (*face_shape, 2)), 0)
    rate = np.where(valid[..., None], field(transfer, ambient.shape), 0)
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (surface, ambient, rate)):
        raise ValueError('expected finite nonnegative humidities and transfer coefficients')
    request = (area * step)[..., None] * rate * np.maximum(surface[..., None] - ambient, 0)
    demand = np.zeros_like(water_mass)
    np.add.at(demand, (slice(None), faces), request.sum(axis=-1)[..., None] / 3)

    available = capacity * np.maximum(temperature - floor, 0) / latent
    loss = np.minimum(demand, np.where(fixed, water_mass, np.minimum(water_mass, available)))
    scale = np.divide(loss, demand, out=np.zeros_like(loss), where=demand > 0)
    actual = request * scale[:, faces].mean(axis=-1, keepdims=True)
    flux = np.divide(actual, step[..., None], out=np.zeros_like(actual), where=step[..., None] > 0)
    heat = loss * latent
    cooling = np.divide(heat, capacity, out=np.zeros_like(heat), where=~fixed & (capacity > 0))
    updated = np.where(~fixed & (loss > 0), np.maximum(temperature - cooling, floor), temperature)
    received = actual.sum(axis=1)
    return ClothEvaporation(area, request, flux, loss, water_mass - loss, updated,
                            np.where(fixed, heat, 0), received, received * latent)
