"""Isotropic thermal expansion with StVK elasticity per original reference volume."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter


class ThermoelasticResult(NamedTuple):
    thermal_gradient: np.ndarray
    elastic_gradient: np.ndarray
    thermal_ratio: np.ndarray
    elastic_ratio: np.ndarray
    volume_ratio: np.ndarray
    volume: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def _det(matrix):
    area = np.cross(matrix[..., 1, :], matrix[..., 2, :])
    return (matrix[..., 0, :] * area).sum(axis=-1)


def mpm_thermoelastic(deformation_gradient, temperature, reference_temperature, expansion_coefficient,
                      reference_volume, lame_lambda, shear_modulus, node_index, weight_gradient,
                      particle_valid, neighbor_valid, nnode) -> ThermoelasticResult:
    """Split F = Fe Ft with Ft = s I, s = 1 + alpha (T - T0).

    W(F,T) = W_StVK(Fe) per original volume V0. At fixed temperature,
    P = dW/dF = Pe / s, so tau = P F.T = Pe Fe.T. Spatial slot forces
    are -V0 tau grad_x N. Ratios are det(Ft), det(Fe), det(F); current
    volume uses the total ratio, not just the mechanical part.

    Scalar fields broadcast to (env, particle). Matrices append (3, 3);
    local node indices and masks append a slot axis, spatial gradients
    and slot forces also append xyz. Grid force is (env, nnode, 3).
    Real outputs use F's precision. Disabled particles, nonfinite inputs,
    nonpositive stretches, volumes or determinants yield zero outputs.
    Missing neighbors do not suppress stress. Active gradients must be finite.
    """
    dtype = deformation_gradient.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), particle_valid.shape)

    initial = field(reference_volume)
    lame = field(lame_lambda)
    shear = field(shear_modulus)
    with np.errstate(invalid='ignore', over='ignore', under='ignore'):
        stretch = 1 + field(expansion_coefficient) * (field(temperature) - field(reference_temperature))
        thermal_ratio = stretch * stretch * stretch
        ratio = _det(deformation_gradient)
        volume = initial * ratio
        enabled = (particle_valid & np.isfinite(lame) & np.isfinite(shear)
                   & np.isfinite(thermal_ratio) & (thermal_ratio > 0)
                   & np.isfinite(ratio) & (ratio > 0) & np.isfinite(volume) & (volume > 0))
        elastic = np.zeros_like(deformation_gradient)
        elastic[enabled] = deformation_gradient[enabled] / stretch[enabled, None, None]

    piola, tau, slots, grid, valid = mpm_stress_scatter(
        elastic, initial, lame, shear, node_index, weight_gradient, enabled, neighbor_valid, nnode)
    piola[valid] /= stretch[valid, None, None]
    elastic[~valid] = 0
    stretch[~valid] = thermal_ratio[~valid] = ratio[~valid] = volume[~valid] = 0
    thermal = stretch[..., None, None] * np.eye(3, dtype=dtype)
    return ThermoelasticResult(thermal, elastic, thermal_ratio, _det(elastic), ratio, volume,
                               piola, tau, slots, grid, valid)
