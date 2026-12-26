"""Cohesionless Drucker-Prager return with zero dilatancy and a tension cutoff."""

from typing import NamedTuple

import numpy as np


class FrictionalYieldResult(NamedTuple):
    trial_pressure: np.ndarray
    trial_deviator: np.ndarray
    trial_shear: np.ndarray
    increment: np.ndarray
    plastic_shear: np.ndarray
    stress: np.ndarray
    slot_force: np.ndarray
    material_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_frictional_yield(trial_stress, plastic_shear, volume, material, shear_modulus, friction,
                         material_valid, node_index, weight_gradient, particle_valid, neighbor_valid,
                         nnode) -> FrictionalYieldResult:
    """Project a symmetric tensile-positive trial Cauchy stress (Pa).

    p = -tr(trial)/3, s = trial + p I, tau = sqrt(s:s/2). For p >= 0
    the shear limit is mu p. Keep elastic trials; above the limit return
    sigma = -p I + (mu p / tau) s at constant pressure. Accumulated
    engineering plastic shear increases once by (tau - mu p)/G on return
    (dimensionless, no hardening). For p < 0 grains separate: zero stress,
    no frictional slip. Form the next trial from corrected stress plus the
    elastic increment, not by replaying the previous overstress.

    Particle fields (env, particle) include current volume (m^3), old
    plastic_shear and integer material ID. Stress appends (3, 3). G (Pa),
    mu (dimensionless cone slope) and material_valid are 1-D material tables.
    Disabled or invalid particles (including unknown materials) retain old
    history and otherwise emit zeros. Neighbors are not needed for return.

    Node IDs and neighbor_valid append a slot axis; finite spatial gradients
    (1/m) append slot and xyz. Scatter -V sigma grad N (N) to material_force
    (env, node, material, xyz) and grid_force (env, node, xyz).
    """
    dtype = trial_stress.dtype
    shear = np.asarray(shear_modulus, dtype=dtype)
    slope = np.asarray(friction, dtype=dtype)
    enabled = material_valid & np.isfinite(shear) & (shear > 0) & np.isfinite(slope) & (slope >= 0)
    current = np.broadcast_to(np.asarray(volume, dtype=dtype), particle_valid.shape)
    history = np.broadcast_to(np.asarray(plastic_shear, dtype=dtype), particle_valid.shape).copy()
    valid = (particle_valid & (material >= 0) & (material < len(enabled))
             & np.isfinite(trial_stress).all(axis=(-2, -1)) & np.isfinite(current) & (current > 0)
             & np.isfinite(history) & (history >= 0))
    valid[valid] = enabled[material[valid]]

    stress = np.zeros_like(trial_stress)
    stress[valid] = trial_stress[valid]
    normal = stress.diagonal(axis1=-2, axis2=-1)
    pressure = -normal.mean(axis=-1)
    deviator = stress.copy()
    axis = np.arange(3)
    differences = normal[..., :, None] - normal[..., None, :]
    deviator[..., axis, axis] = differences.sum(axis=-1) / 3
    tau = np.sqrt((deviator**2).sum(axis=(-2, -1)) / 2)
    limit = np.zeros_like(tau)
    limit[valid] = slope[material[valid]] * pressure[valid]
    flowing = (pressure >= 0) & (tau > limit)
    increment = np.zeros_like(tau)
    increment[flowing] = (tau[flowing] - limit[flowing]) / shear[material[flowing]]
    history[flowing] += increment[flowing]
    scale = limit[flowing] / tau[flowing]
    stress[flowing] = (scale[:, None, None] * deviator[flowing]
                       - pressure[flowing, None, None] * np.eye(3, dtype=dtype))
    stress[pressure < 0] = 0

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros(weight_gradient.shape, dtype=dtype)
    gradient = np.asarray(weight_gradient[active], dtype=dtype)
    force[active] = -current[env, particle, None] * (stress[env, particle] @ gradient[..., None])[..., 0]
    phases = np.zeros((len(valid), nnode, len(enabled), 3), dtype=dtype)
    np.add.at(phases, (env, node, material[env, particle]), force[active])
    return FrictionalYieldResult(pressure, deviator, tau, increment, history, stress, force, phases,
                                 phases.sum(axis=2), valid)
