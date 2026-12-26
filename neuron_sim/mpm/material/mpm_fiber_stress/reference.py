"""Tension-only material fibers superposed on elastic MPM particles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter


class MpmFiberStress(NamedTuple):
    current_direction: np.ndarray
    stretch: np.ndarray
    fiber_energy: np.ndarray
    fiber_piola: np.ndarray
    first_piola: np.ndarray
    kirchhoff: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_fiber_stress(deformation_gradient, reference_volume, lame_lambda, shear_modulus,
                     reference_direction, stretch_threshold, stiffness, node_index, weight_gradient,
                     particle_valid, neighbor_valid, nnode) -> MpmFiberStress:
    """Add fibers to mpm_stress_scatter, retaining its grid and validity conventions.

    Directions broadcast to (env, particle, family, 3); include the family
    axis even for one fiber. Positive thresholds and nonnegative stiffnesses
    broadcast to (env, particle, family). For unit reference axis a, return
    F a / L, L = |F a| and V0 k max(L - threshold, 0)^2 / 2 per family.
    Zero stiffness removes tension but preserves geometry. Invalid particles
    have zero fiber outputs. Fiber P sums families; P, tau and forces include
    the elastic base. Real outputs use the precision of F.
    """
    piola, tau, force, grid, valid = mpm_stress_scatter(
        deformation_gradient, reference_volume, lame_lambda, shear_modulus, node_index,
        weight_gradient, particle_valid, neighbor_valid, nnode)
    dtype = deformation_gradient.dtype
    direction = np.asarray(reference_direction, dtype=dtype)
    if direction.ndim < 2 or direction.shape[-1] != 3:
        raise ValueError('expected reference directions ending in (family, 3)')
    shape = (*valid.shape, direction.shape[-2])
    axes = np.broadcast_to(direction, (*shape, 3))[valid]
    threshold = np.broadcast_to(np.asarray(stretch_threshold, dtype=dtype), shape)[valid]
    modulus = np.broadcast_to(np.asarray(stiffness, dtype=dtype), shape)[valid]
    volume = np.broadcast_to(np.asarray(reference_volume, dtype=dtype), valid.shape)
    length = np.linalg.norm(axes, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite nonzero reference directions')
    if not np.all(np.isfinite(threshold) & (threshold > 0) & np.isfinite(modulus) & (modulus >= 0)):
        raise ValueError('expected finite positive stretch thresholds and finite nonnegative stiffness')

    axes /= length[..., None]
    mapped = axes @ deformation_gradient[valid].swapaxes(-1, -2)
    stretch = np.zeros(shape, dtype=dtype)
    stretch[valid] = np.linalg.norm(mapped, axis=-1)
    current = np.zeros((*shape, 3), dtype=dtype)
    current[valid] = mapped / stretch[valid, :, None]
    extension = np.maximum(stretch[valid] - threshold, 0)
    tension = modulus * extension
    energy = np.zeros_like(stretch)
    energy[valid] = 0.5 * volume[valid, None] * tension * extension
    fiber = np.zeros_like(piola)
    fiber[valid] = current[valid].swapaxes(-1, -2) @ (tension[..., None] * axes)
    fiber_tau = np.zeros_like(tau)
    fiber_tau[valid] = fiber[valid] @ deformation_gradient[valid].swapaxes(-1, -2)
    piola += fiber
    tau += fiber_tau

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    gradient = np.asarray(weight_gradient[active], dtype=dtype)
    delta = -volume[env, particle, None] * (fiber_tau[env, particle] @ gradient[..., None])[..., 0]
    force[active] += delta
    np.add.at(grid, (env, node_index[active]), delta)
    return MpmFiberStress(current, stretch, energy, fiber, piola, tau, force, grid, valid)
