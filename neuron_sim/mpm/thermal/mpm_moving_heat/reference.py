"""Moving volumetric heat sources on a frozen MPM particle configuration."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase


class MovingHeat(NamedTuple):
    supplied_heat: np.ndarray
    absorbed_heat: np.ndarray
    unabsorbed_heat: np.ndarray
    source_particle_heat: np.ndarray
    particle_heat: np.ndarray
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    liquid_fraction: np.ndarray


def run(position, mass, volume, material, valid, enthalpy, specific_heat, solidus, liquidus,
        latent_heat, start, end, radius, power, material_mask, dt, *, enabled=True) -> MovingHeat:
    """Deposit constant power along each step's straight segment from start to end.

    Particle and source scalars use (env, particle) and (env, source); vectors
    append xyz. Thermal tables use (material,), material_mask (env, source,
    material). dt is scalar or per environment, enabled broadcasts over sources.
    Four equal time slices deposit at their midpoints with weights proportional
    to volume * max(0, radius**2 - distance**2). Empty slices are not retried.

    The first three ledgers are per source; the fourth appends a particle axis.
    Remaining outputs are per particle. Feed total particle_enthalpy back next
    step. Invalid or nonpositive mass/volume slots keep H and emit zero T and f.
    A supported particle whose position or enthalpy is not finite takes no heat
    and is not counted in any source's share: it keeps H, and T and f are
    recovered from that H (NaN for a NaN H).
    """
    dtype = mass.dtype
    tables = (specific_heat, solidus, liquidus, latent_heat)
    fields = (position, volume, enthalpy, start, end, radius, power, *tables)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected common float32 or float64 precision')
    if material.dtype.kind not in 'iu' or valid.dtype != np.bool_ or material_mask.dtype != np.bool_:
        raise TypeError('expected integer material IDs and boolean masks')
    if (mass.ndim != 2 or position.shape != (*mass.shape, 3)
            or any(field.shape != mass.shape for field in (volume, material, valid, enthalpy))):
        raise ValueError('expected matching particle fields')
    if specific_heat.ndim != 1 or any(field.shape != specific_heat.shape for field in tables):
        raise ValueError('expected one thermal parameter per material')
    if (power.ndim != 2 or len(power) != len(mass) or radius.shape != power.shape
            or start.shape != (*power.shape, 3) or end.shape != start.shape
            or material_mask.shape != (*power.shape, len(specific_heat))):
        raise ValueError('expected matching source fields and material mask')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(mass),))
    enabled = np.broadcast_to(enabled, power.shape)
    if enabled.dtype != np.bool_:
        raise TypeError('expected boolean enabled')
    if (not np.isfinite(dt).all() or np.any(dt < 0) or np.any(radius[enabled] <= 0)
            or any(not np.isfinite(field[enabled]).all() for field in (start, end, radius, power))):
        raise ValueError('expected finite sources, positive radius and finite nonnegative dt')

    supported = valid & (mass > 0) & (volume > 0)
    ids = material[supported]
    if np.any(ids < 0) or np.any(ids >= len(specific_heat)):
        raise IndexError('active particle material outside thermal table')
    heat, lower, upper, latent = (field[ids] for field in tables)
    if (np.any(heat <= 0) or np.any(lower > upper) or np.any(latent < 0)
            or any(not np.isfinite(field).all() for field in (heat, lower, upper, latent))
            or any(not np.isfinite(field[supported]).all() for field in (mass, volume))):
        raise ValueError('invalid active particle state or thermal parameters')
    active = supported & np.isfinite(position).all(axis=-1) & np.isfinite(enthalpy)

    supplied = np.where(enabled, power, 0) * dt[:, None]
    missed = np.zeros_like(power)
    deposited = np.zeros((*power.shape, mass.shape[1]), dtype=dtype)
    env, particle = np.nonzero(active)
    allowed = np.zeros_like(deposited, dtype=bool)
    allowed[env, :, particle] = material_mask[env, :, material[env, particle]]
    sizes = np.where(allowed & enabled[..., None], volume[:, None, :], 0)
    points = np.where(active[..., None], position, 0)
    origin = np.where(enabled[..., None], start, 0)
    travel = np.where(enabled[..., None], end, 0) - origin
    radius_sq = np.square(np.where(enabled, radius, 0))
    for time in (0.125, 0.375, 0.625, 0.875):
        center = origin + time * travel
        offset = points[:, None, :, :] - center[:, :, None, :]
        distance_sq = np.sum(offset * offset, axis=-1)
        weight = sizes * np.maximum(radius_sq[..., None] - distance_sq, 0)
        total = weight.sum(axis=-1)
        missed += np.where(total == 0, supplied / 4, 0)
        share = weight / np.where(total > 0, total, 1)[..., None]
        deposited += share * (supplied / 4)[..., None]

    received = deposited.sum(axis=1)
    updated = enthalpy.copy()
    np.add(updated, received, out=updated, where=received != 0)
    temperature = np.zeros_like(mass)
    fraction = np.zeros_like(mass)
    temperature[supported], fraction[supported] = _phase(updated[supported], mass[supported] * heat, lower, upper,
                                                         mass[supported] * latent)
    return MovingHeat(supplied, deposited.sum(axis=-1), missed, deposited, received, updated, temperature, fraction)
