"""Newtonian shear and bulk viscosity on an existing spatial MPM stencil."""

from typing import NamedTuple

import numpy as np


class ViscousResult(NamedTuple):
    velocity_gradient: np.ndarray
    deviatoric_rate: np.ndarray
    divergence: np.ndarray
    stress: np.ndarray
    dissipation: np.ndarray
    grid_force: np.ndarray


def scatter(grid_velocity, node_index, weight_gradient, volume, shear_viscosity, bulk_viscosity,
            particle_valid, neighbor_valid):
    """Gather L = sum(v outer grad N) and scatter -V sigma grad N without rescaling.

    Grid velocity and force are (env, node, 3). Indices and neighbor masks
    append a slot axis to particle_valid (env, particle); physical gradients
    append xyz to those slots. Current volume (m³) and both viscosities (Pa s)
    broadcast to particle shape. Disabled particles and masked or zero-gradient
    slots need no usable index. Participating material values must be finite
    and nonnegative. Particle tensors append (3, 3); divergence is tr(L) and
    dissipation is power per particle (W), not power density.
    """
    dtype = grid_velocity.dtype
    if dtype not in (np.float32, np.float64) or weight_gradient.dtype != dtype:
        raise TypeError('velocity and gradient must share float32 or float64 precision')
    active = particle_valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    supported = active.any(axis=-1)

    def material(value):
        values = np.broadcast_to(np.asarray(value, dtype=dtype), particle_valid.shape)
        field = np.where(supported, values, 0)
        if not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative volume and viscosities')
        return field

    volume = material(volume)
    shear = material(shear_viscosity)
    bulk = material(bulk_viscosity)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_velocity.shape[1]):
        raise IndexError('active node index outside grid')
    gradient = weight_gradient[env, particle, slot]
    flow = np.zeros((*particle_valid.shape, 3, 3), dtype=dtype)
    np.add.at(flow, (env, particle), grid_velocity[env, node, :, None] * gradient[:, None, :])

    divergence = flow.trace(axis1=-2, axis2=-1)
    identity = np.eye(3, dtype=dtype)
    deviator = (flow + flow.swapaxes(-1, -2)) * 0.5 - (divergence / 3)[..., None, None] * identity
    stress = (2 * shear)[..., None, None] * deviator + (bulk * divergence)[..., None, None] * identity
    dissipation = volume * (2 * shear * (deviator**2).sum(axis=(-2, -1)) + bulk * divergence**2)

    traction = (stress[env, particle] @ gradient[..., None])[..., 0]
    force = np.zeros_like(grid_velocity)
    np.add.at(force, (env, node), -volume[env, particle, None] * traction)
    return ViscousResult(flow, deviator, divergence, stress, dissipation, force)
