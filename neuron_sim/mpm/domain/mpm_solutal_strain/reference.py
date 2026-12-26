"""Isotropic solutal expansion and StVK response on a shared MPM grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.thermal.mpm_thermoelastic.reference import mpm_thermoelastic


class SolutalStrainResult(NamedTuple):
    free_gradient: np.ndarray
    elastic_gradient: np.ndarray
    free_ratio: np.ndarray
    elastic_ratio: np.ndarray
    volume_ratio: np.ndarray
    volume: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    cauchy: np.ndarray
    energy: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_solutal_strain(deformation_gradient, concentration, reference_concentration, material,
                       expansion_coefficient, reference_volume, lame_lambda, shear_modulus,
                       node_index, weight_gradient, particle_valid, neighbor_valid, nnode,
                       *, species_present=True) -> SolutalStrainResult:
    """Split F = Fe Fs, Fs = (1 + beta[material] (c - c0)) I without updating c0.

    Concentrations are mass fractions. Zero is a real concentration;
    species_present=False instead suppresses expansion, not elasticity.
    Particle fields broadcast to (env, particle), except material which has
    that shape and indexes a 1D coefficient table. Invalid fractions outside
    [0, 1], missing table entries or nonfinite beta invalidate participating
    particles. Disabled or invalid particles (including nonpositive or
    nonfinite volume ratios) have zero outputs as in the thermoelastic response.

    Energy is V0 W(Fe), piola is dW/dF at fixed concentration, cauchy is
    tau / det(F). Spatial gradients and environment-local nodes follow the thermoelastic response.
    """
    dtype = deformation_gradient.dtype
    if dtype not in (np.float32, np.float64) or material.dtype.kind not in 'iu':
        raise TypeError('expected float32/float64 deformation and integer material')
    coefficients = np.asarray(expansion_coefficient, dtype=dtype)
    shape = particle_valid.shape
    if coefficients.ndim != 1 or material.shape != shape or deformation_gradient.shape != (*shape, 3, 3):
        raise ValueError('expected a coefficient vector and matching particle fields')

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    present = np.broadcast_to(np.asarray(species_present, dtype=bool), shape)
    current = np.where(present, field(concentration), 0)
    reference = np.where(present, field(reference_concentration), 0)
    coupled = particle_valid & present & (material >= 0) & (material < coefficients.size)
    coupled &= (current >= 0) & (current <= 1) & (reference >= 0) & (reference <= 1)
    beta = np.zeros(shape, dtype=dtype)
    beta[coupled] = coefficients[material[coupled]]
    enabled = particle_valid & (~present | coupled)
    response = mpm_thermoelastic(
        deformation_gradient, current, reference, beta, reference_volume, lame_lambda, shear_modulus,
        node_index, weight_gradient, enabled, neighbor_valid, nnode)

    valid = response.valid
    elastic = response.elastic_gradient[valid]
    strain = (elastic.swapaxes(-1, -2) @ elastic - np.eye(3, dtype=dtype)) * 0.5
    trace = strain.trace(axis1=-2, axis2=-1)
    energy = np.zeros(shape, dtype=dtype)
    energy[valid] = field(reference_volume)[valid] * (
        0.5 * field(lame_lambda)[valid] * trace**2
        + field(shear_modulus)[valid] * (strain * strain).sum(axis=(-2, -1)))
    cauchy = np.zeros_like(deformation_gradient)
    cauchy[valid] = response.tau[valid] / response.volume_ratio[valid, None, None]
    return SolutalStrainResult(
        response.thermal_gradient, response.elastic_gradient, response.thermal_ratio,
        response.elastic_ratio, response.volume_ratio, response.volume, response.piola,
        response.tau, cauchy, energy, response.slot_force, response.grid_force, valid)
