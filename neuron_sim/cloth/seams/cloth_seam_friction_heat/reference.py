"""Dissipation and heat deposition from applied cloth stitch friction."""

from typing import NamedTuple

import numpy as np


class ClothSeamFrictionHeat(NamedTuple):
    power: np.ndarray
    work: np.ndarray
    heat: np.ndarray
    side_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


def cloth_seam_friction_heat(
    point_velocity, tangential_force, edges, coordinate, temperature, heat_capacity,
    effusivity, dt, active=True, sliding=True, heat_fraction=1.0,
) -> ClothSeamFrictionHeat:
    """Deposit friction heat for one step without solving for slip.

    Use cloth_seam point_velocity (E,S,2,3) and static edges (S,2,2)
    with coordinates (S,2). tangential_force (E,S,3) is the actual world
    force on side 0 in N, opposite on side 1, excluding normal and trial
    loads. Velocities (m/s), force and temperature (E,V) share precision.

    Current intact/enabled mask active, sliding mask, dt (s) and converted
    fraction broadcast to (E,S). Only negative net mechanical power heats
    the seam. Power (W), dissipated work and converted heat (J) are per
    stitch. Effusivities (E,S,2) split heat in direct proportion. Node
    capacities (E,V) are in J/K. Feed returned temperatures into the next step.
    """
    dtype = temperature.dtype
    if dtype not in (np.float32, np.float64) or point_velocity.dtype != dtype or tangential_force.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (seam, 2, 2)')
    if temperature.ndim != 2 or not np.all(np.isfinite(temperature)):
        raise ValueError('expected finite temperatures (env, node)')
    if np.any(edges < 0) or np.any(edges >= temperature.shape[1]):
        raise IndexError('cloth node index out of bounds')
    shape = (len(temperature), len(edges))
    if point_velocity.shape != shape + (2, 3) or tangential_force.shape != shape + (3,):
        raise ValueError('expected two point velocities and one tangential force per stitch')
    active = np.broadcast_to(active, shape)
    sliding = np.broadcast_to(sliding, shape)
    if active.dtype != np.bool_ or sliding.dtype != np.bool_:
        raise TypeError('expected boolean active and sliding masks')

    def field(value, size):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), size)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative parameters')
        return array

    coordinate = field(coordinate, edges.shape[:2])
    fraction = field(heat_fraction, shape)
    if np.any(coordinate > 1) or np.any(fraction > 1):
        raise ValueError('expected coordinates and heat fractions in [0, 1]')
    capacity = field(heat_capacity, temperature.shape)
    sides = field(effusivity, shape + (2,))
    total = sides.sum(axis=-1, keepdims=True)
    if np.any(capacity == 0) or np.any(total == 0):
        raise ValueError('expected positive capacity and positive combined effusivity')

    enabled = (active & sliding)[..., None]
    velocity = np.where(enabled[..., None], point_velocity, 0)
    force = np.where(enabled, tangential_force, 0)
    if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(force)):
        raise ValueError('expected finite sliding velocities and forces')
    relative = velocity[:, :, 1] - velocity[:, :, 0]
    power = np.maximum((force * relative).sum(axis=-1), 0)
    work = power * field(dt, shape)
    heat = work * fraction
    side_heat = heat[..., None] * (sides / total)
    weights = np.stack((1 - coordinate, coordinate), axis=-1)
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), edges), side_heat[..., None] * weights)
    updated = temperature.copy()
    np.add(temperature, node_heat / capacity, out=updated, where=node_heat != 0)
    return ClothSeamFrictionHeat(power, work, heat, side_heat, node_heat, updated)
