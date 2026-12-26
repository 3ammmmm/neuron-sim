"""Synchronous explicit heat exchange across two particle sets."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.mpm_sph_heat.static import BINDING as BINDING
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve.reference import run as apply_heat


class ParticleHeat(NamedTuple):
    neighbor: np.ndarray
    pair_heat: np.ndarray
    mpm_heat: np.ndarray
    sph_heat: np.ndarray
    mpm_specific_enthalpy: np.ndarray
    mpm_temperature: np.ndarray
    sph_temperature: np.ndarray
    mpm_fixed_heat: np.ndarray
    sph_fixed_heat: np.ndarray


def _particles(position, temperature, scale, material, valid, fixed, conductivity, dtype, nenv):
    if temperature.ndim != 2 or len(temperature) != nenv or position.shape != (*temperature.shape, 3):
        raise ValueError('expected temperatures (env, particle) and xyz positions')
    if any(field.shape != temperature.shape for field in (scale, material, valid, fixed)):
        raise ValueError('inconsistent particle fields')
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_ or material.dtype.kind not in 'iu':
        raise TypeError('expected boolean masks and integer materials')
    if any(field.dtype != dtype for field in (position, temperature, scale, conductivity)):
        raise TypeError('expected common particle precision')
    if conductivity.ndim != 1 or not np.isfinite(conductivity).all() or np.any(conductivity < 0):
        raise ValueError('expected finite nonnegative material conductivities')
    finite = all(np.isfinite(field[valid]).all() for field in (position, temperature, scale))
    if np.any(scale[valid] <= 0) or not finite:
        raise ValueError('expected finite live particles with positive mass or capacity')
    ids = material[valid]
    if np.any(ids < 0) or np.any(ids >= len(conductivity)):
        raise ValueError('live material out of range')
    result = np.zeros_like(temperature)
    result[valid] = conductivity[ids]
    return result


def mpm_sph_heat(mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
                 sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
                 mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
                 reference_temperature, reference_enthalpy, smoothing_length, dt, substeps) -> ParticleHeat:
    """Advance (env, particle) states without mutation or slot history.

    Current material IDs index separate conductance tables (W/K); MPM IDs
    also select the piecewise linear specific heat curves. SPH capacity is
    total J/K. Released (invalid) slots retain T and have zero ledgers.
    Radius h and dt are scalar or per environment. During the positive fixed
    count of equal substeps geometry stays frozen. Each live pair at r<h
    uses harmonic conductance times Poly6 normalized by its value at zero.
    Pair arrays are (env, MPM, SPH); positive J enter MPM. Endpoint gains
    exclude external fixed-temperature supplies (positive inward).
    """
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected a positive integer substep count')
    dtype = mpm_temperature.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    nenv = len(mpm_temperature)
    radius, duration = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,)) for value in (smoothing_length, dt))
    if not np.isfinite(radius).all() or np.any(radius <= 0) or not np.isfinite(duration).all() or np.any(duration < 0):
        raise ValueError('expected finite positive radius and nonnegative dt')
    mpm_coeff = _particles(mpm_position, mpm_temperature, mpm_mass, mpm_material, mpm_valid, mpm_fixed,
                           mpm_conductivity, dtype, nenv)
    sph_coeff = _particles(sph_position, sph_temperature, sph_capacity, sph_material, sph_valid, sph_fixed,
                           sph_conductivity, dtype, nenv)
    if knot_temperature.ndim != 2 or len(knot_temperature) != len(mpm_conductivity):
        raise ValueError('expected one curve per MPM material')

    neighbor = mpm_valid[:, :, None] & sph_valid[:, None, :]
    env, left, right = np.nonzero(neighbor)
    delta = mpm_position[env, left] - sph_position[env, right]
    distance2 = np.sum(delta * delta, axis=1)
    radius2 = radius[env] ** 2
    inside = distance2 < radius2
    neighbor[env, left, right] = inside
    weight = (1 - distance2[inside] / radius2[inside]) ** 3
    env, left, right = np.nonzero(neighbor)
    source, target = (env, left), (env, right)
    first, second = mpm_coeff[source], sph_coeff[target]
    harmonic = np.divide(2 * first * second, first + second, out=np.zeros_like(first), where=first + second > 0)
    factor = (duration[env] / int(substeps)) * harmonic * weight

    pair_heat = np.zeros(neighbor.shape, dtype=dtype)
    mpm_next = mpm_temperature
    sph_next = sph_temperature
    for _ in range(substeps):
        pair_heat[neighbor] += factor * (sph_next[target] - mpm_next[source])
        mpm_heat = pair_heat.sum(axis=2)
        sph_heat = -pair_heat.sum(axis=1)
        state = apply_heat(mpm_mass, mpm_temperature, np.where(mpm_fixed, 0, mpm_heat), mpm_material, mpm_valid,
                           knot_temperature, specific_heat, reference_temperature, reference_enthalpy)
        mpm_next = state.particle_temperature
        moving = sph_valid & ~sph_fixed & (sph_heat != 0)
        sph_next = sph_temperature.copy()
        sph_next[moving] += sph_heat[moving] / sph_capacity[moving]

    return ParticleHeat(neighbor, pair_heat, mpm_heat, sph_heat, state.specific_enthalpy, mpm_next, sph_next,
                        np.where(mpm_fixed, -mpm_heat, 0), np.where(sph_fixed, -sph_heat, 0))
