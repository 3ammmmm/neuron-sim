"""Directional thermal expansion and StVK forces on a shared MPM grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter
from neuron_sim.mpm.thermal.mpm_thermoelastic.reference import _det


class AnisoExpansionResult(NamedTuple):
    thermal_gradient: np.ndarray
    elastic_gradient: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray
    nonpositive_stretch: np.ndarray
    invalid_frame: np.ndarray


def mpm_aniso_expansion(deformation_gradient, temperature, reference_temperature, expansion_coefficient,
                        reference_axes, reference_volume, lame_lambda, shear_modulus, node_index,
                        weight_gradient, particle_valid, neighbor_valid, nnode) -> AnisoExpansionResult:
    """Split F = Fe Ft, Ft = A.T diag(1 + alpha (T - T0)) A.

    Orthonormal reference axes are rows of A, in coefficient order. Scalars
    broadcast to (env, particle), coefficients append xyz, matrices append
    (3, 3). Real outputs use F's precision. P = Pe Ft^-T differentiates the
    energy per original volume with respect to total F. Spatial slots apply
    -V0 tau grad(N), tau = Pe Fe.T, to environment-local nodes.

    Diagnostics only flag enabled particles. Invalid material or geometry
    gives zero numerical outputs; empty support does not disable stress.
    """
    dtype = deformation_gradient.dtype
    identity = np.eye(3, dtype=dtype)

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (*particle_valid.shape, *tail))

    axes = field(reference_axes, 3, 3)
    initial = field(reference_volume)
    lame = field(lame_lambda)
    shear = field(shear_modulus)
    with np.errstate(invalid='ignore', over='ignore', under='ignore'):
        metric = axes @ axes.swapaxes(-1, -2)
        orthogonal = (np.abs(metric - identity) <= 16 * np.finfo(dtype).eps).all(axis=(-2, -1))
        invalid_frame = particle_valid & ~orthogonal
        delta = field(temperature) - field(reference_temperature)
        stretch = 1 + field(expansion_coefficient, 3) * delta[..., None]
        nonpositive = particle_valid & (stretch <= 0).any(axis=-1)
        ratio = _det(deformation_gradient)
        volume = initial * ratio
        enabled = (particle_valid & orthogonal & ~nonpositive & np.isfinite(stretch).all(axis=-1)
                   & np.isfinite(lame) & np.isfinite(shear) & np.isfinite(ratio) & (ratio > 0)
                   & np.isfinite(volume) & (volume > 0))

    basis = axes[enabled]

    def tensor(values):
        """Separate the isotropic part so equal stretches give exactly s I."""
        base = values.min(axis=-1, keepdims=True)
        return base[..., None] * identity + basis.transpose(0, 2, 1) @ ((values - base)[..., None] * basis)

    thermal = np.zeros_like(deformation_gradient)
    elastic = np.zeros_like(deformation_gradient)
    inverse = np.zeros_like(deformation_gradient)
    with np.errstate(over='ignore', invalid='ignore'):
        thermal[enabled] = tensor(stretch[enabled])
        inverse[enabled] = tensor(1 / stretch[enabled])
        elastic[enabled] = identity + (deformation_gradient[enabled] - thermal[enabled]) @ inverse[enabled]

    piola, tau, slots, grid, valid = mpm_stress_scatter(
        elastic, initial, lame, shear, node_index, weight_gradient, enabled, neighbor_valid, nnode)
    piola[valid] = piola[valid] @ inverse[valid].transpose(0, 2, 1)
    thermal[~valid] = elastic[~valid] = 0
    return AnisoExpansionResult(thermal, elastic, piola, tau, slots, grid, valid, nonpositive, invalid_frame)
