"""Small-strain J2 plasticity with linear isotropic hardening, without pressure."""

from typing import NamedTuple

import numpy as np


class DeviatoricPlasticityResult(NamedTuple):
    trial: np.ndarray
    trial_equivalent: np.ndarray
    increment: np.ndarray
    plastic_strain: np.ndarray
    equivalent_plastic_strain: np.ndarray
    stress: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_deviatoric_plasticity(strain, plastic_strain, equivalent_plastic_strain, volume,
                               shear_modulus, yield_stress, hardening_modulus, node_index,
                               weight_gradient, particle_valid, neighbor_valid, nnode) -> DeviatoricPlasticityResult:
    """Return deviatoric Cauchy stress and both updated history fields.

    Use total infinitesimal strain (symmetric part of displacement gradient,
    tensor shear), not an increment. Old plastic strain is symmetric and
    traceless. Tensors have shape (env, particle, 3, 3); scalar fields broadcast
    to particle_valid.shape (env, particle). Stress and moduli are in Pa.
    Trial q = sqrt(3/2 s:s); yield strength = yield_stress + H alpha, where
    alpha is accumulated equivalent plastic strain. No finite rotations.

    Scatter -V stress grad_x N using current volume and finite spatial gradients.
    Indices and neighbor masks append a slot axis, gradients append slot and xyz.
    Grid shape is (env, nnode, 3). Disabled or invalid particles retain history
    and emit zeros otherwise; missing neighbors do not disable material updates.
    """
    dtype = strain.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), particle_valid.shape)

    old = np.asarray(plastic_strain, dtype=dtype)
    alpha = field(equivalent_plastic_strain)
    current = field(volume)
    shear = field(shear_modulus)
    initial = field(yield_stress)
    hardening = field(hardening_modulus)
    valid = (particle_valid & np.isfinite(strain).all(axis=(-2, -1)) & np.isfinite(old).all(axis=(-2, -1))
             & np.isfinite(current) & (current > 0) & np.isfinite(alpha) & (alpha >= 0)
             & np.isfinite(shear) & (shear >= 0) & np.isfinite(initial) & (initial >= 0)
             & np.isfinite(hardening) & (hardening >= 0))

    elastic = strain[valid] - old[valid]
    diagonal = np.arange(3)
    normal = elastic[:, diagonal, diagonal]
    differences = normal[:, :, None] - normal[:, None, :]
    elastic[:, diagonal, diagonal] = differences.sum(axis=-1) / 3
    trial = np.zeros_like(strain)
    trial[valid] = 2 * shear[valid, None, None] * elastic
    normal = trial[..., diagonal, diagonal]
    difference = normal - np.roll(normal, 1, axis=-1)
    tangential = trial[..., (0, 1, 2), (1, 2, 0)]
    equivalent = np.sqrt(0.5 * (difference**2).sum(axis=-1) + 3 * (tangential**2).sum(axis=-1))
    strength = np.zeros_like(equivalent)
    strength[valid] = initial[valid] + hardening[valid] * alpha[valid]
    flowing = equivalent > strength
    increment = np.zeros_like(equivalent)
    increment[flowing] = ((equivalent[flowing] - strength[flowing])
                          / (3 * shear[flowing] + hardening[flowing]))
    updated = alpha.copy()
    updated[flowing] += increment[flowing]
    ratio = 1.5 * increment[flowing] / equivalent[flowing]
    plastic = old.copy()
    plastic[flowing] += ratio[:, None, None] * trial[flowing]
    stress = trial.copy()
    radius = initial[flowing] + hardening[flowing] * updated[flowing]
    stress[flowing] *= (radius / equivalent[flowing])[:, None, None]

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros(weight_gradient.shape, dtype=dtype)
    gradient = np.asarray(weight_gradient[active], dtype=dtype)
    force[active] = -current[env, particle, None] * (stress[env, particle] @ gradient[..., None])[..., 0]
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[active])
    return DeviatoricPlasticityResult(trial, equivalent, increment, plastic, updated, stress, force, grid, valid)
