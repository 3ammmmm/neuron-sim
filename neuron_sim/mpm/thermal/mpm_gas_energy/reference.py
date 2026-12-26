"""Ideal-gas MPM pressure scatter and adiabatic energy update."""

from typing import NamedTuple

import numpy as np


class GasEnergy(NamedTuple):
    density: np.ndarray
    pressure_before: np.ndarray
    grid_force: np.ndarray
    work: np.ndarray
    specific_energy: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    valid: np.ndarray
    abnormal: np.ndarray


def mpm_gas_energy(mass, volume_before, volume_after, specific_energy, specific_heat,
                   gamma, external_heat, node_index, weight_gradient, particle_valid,
                   neighbor_valid, nnode) -> GasEnergy:
    """Scatter +V p grad N at the current state, then compress and add heat.

    Particle fields broadcast to mass (environment, particle) in its precision.
    Density is current; temperature and pressure are final. Work on the gas
    and signed external heat are joules per particle, specific energy is J/kg.
    Node indices and masks append a slot axis, spatial gradients append xyz.
    Grid force has shape (environment, nnode, 3).

    Disabled and massless particles are empty. An invalid occupied state flags
    the whole environment as abnormal. Empty or rejected particles retain
    their input specific energy and contribute no derived output or force.
    """
    dtype = mass.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), mass.shape)

    old, new, energy = map(field, (volume_before, volume_after, specific_energy))
    capacity, ratio, heat = map(field, (specific_heat, gamma, external_heat))
    occupied = particle_valid & (mass != 0)
    with np.errstate(all='ignore'):
        density = mass / old
        before = (ratio - 1) * density * energy
        load = old * before
        adiabatic = energy * (old / new) ** (ratio - 1)
        work = mass * (adiabatic - energy)
        updated = adiabatic + heat / mass
        temperature = updated / capacity
        pressure = (ratio - 1) * (mass / new) * updated

    physical = (ratio > 1) & (energy >= 0) & (updated >= 0)
    for value in (mass, old, new, capacity):
        physical &= np.isfinite(value) & (value > 0)
    for value in (ratio, energy, heat, density, before, load, work, updated, temperature, pressure):
        physical &= np.isfinite(value)
    abnormal = np.any(occupied & ~physical, axis=1)
    valid = occupied & ~abnormal[:, None]
    updated[~valid] = energy[~valid]
    for value in (density, before, work, temperature, pressure):
        value[~valid] = 0

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros((len(mass), nnode, 3), dtype=dtype)
    gradient = np.asarray(weight_gradient[env, particle, slot], dtype=dtype)
    np.add.at(force, (env, node), load[env, particle, None] * gradient)
    return GasEnergy(density, before, force, work, updated, temperature, pressure, valid, abnormal)
