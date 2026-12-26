"""Regularized Bingham flow and local dissipative heating on an MPM stencil."""

from typing import NamedTuple

import numpy as np


class YieldFluid(NamedTuple):
    velocity_gradient: np.ndarray
    deviatoric_rate: np.ndarray
    shear_rate: np.ndarray
    effective_viscosity: np.ndarray
    stress: np.ndarray
    dissipation_power: np.ndarray
    dissipated_work: np.ndarray
    grid_force: np.ndarray
    particle_heat: np.ndarray
    temperature: np.ndarray


def mpm_yield_fluid(grid_velocity, node_index, weight_gradient, volume, yield_stress,
                    plastic_viscosity, regularization, heat_capacity, temperature, dt,
                    particle_valid, neighbor_valid) -> YieldFluid:
    """Use D = dev(sym L), gamma = sqrt(2 D:D), eta = mu + tau_y / hypot(gamma, epsilon).

    Grid vectors are (env, node, 3). Indices and masks append a slot axis to
    particle_valid (env, particle); spatial gradients append xyz to slots.
    Temperature has particle shape. Current volume, yield stress (Pa), plastic
    viscosity (Pa s), positive epsilon (1/s) and total heat capacity (J/K)
    broadcast to particles. dt is scalar or per environment (seconds).

    Stress is deviatoric only. Power V stress:D (W) times dt gives work (J).
    All work becomes local heat except at zero capacity, where work is still
    reported but no heat is stored. Unsupported particles retain temperature
    and return zero mechanical fields. Masked and zero-gradient slots are inert.
    """
    dtype = grid_velocity.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype or weight_gradient.dtype != dtype:
        raise TypeError('velocity, gradient and temperature must share float32 or float64 precision')
    shape = particle_valid.shape
    if (len(shape) != 2 or temperature.shape != shape or grid_velocity.ndim != 3
            or grid_velocity.shape[0] != shape[0] or grid_velocity.shape[2] != 3
            or node_index.ndim != 3 or node_index.shape[:2] != shape
            or neighbor_valid.shape != node_index.shape or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent grid, particle or stencil dimensions')
    if node_index.dtype.kind not in 'iu' or particle_valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected integer indices and boolean masks')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (shape[0],))
    if not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('expected finite nonnegative dt')
    active = particle_valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    supported = active.any(axis=-1)

    def material(value, default=0):
        values = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        field = np.where(supported, values, default)
        if not np.isfinite(field).all() or np.any(field < 0):
            raise ValueError('expected finite nonnegative material fields')
        return field

    volume, threshold, plastic, capacity = map(material, (volume, yield_stress, plastic_viscosity, heat_capacity))
    epsilon = material(regularization, default=1)
    if np.any(epsilon == 0):
        raise ValueError('regularization must be positive')

    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_velocity.shape[1]):
        raise IndexError('active node index outside grid')
    gradient = weight_gradient[env, particle, slot]
    velocity = grid_velocity[env, node]
    if not np.isfinite(gradient).all() or not np.isfinite(velocity).all():
        raise ValueError('nonfinite active stencil')
    flow = np.zeros((*shape, 3, 3), dtype=dtype)
    np.add.at(flow, (env, particle), velocity[:, :, None] * gradient[:, None, :])
    mean = flow.trace(axis1=-2, axis2=-1) / 3
    rate = (flow + flow.swapaxes(-1, -2)) * 0.5 - mean[..., None, None] * np.eye(3, dtype=dtype)
    shear = np.sqrt(2 * (rate * rate).sum(axis=(-2, -1)))
    viscosity = plastic + threshold / np.hypot(shear, epsilon)
    stress = (2 * viscosity)[..., None, None] * rate
    power = volume * (stress * rate).sum(axis=(-2, -1))
    work = step[:, None] * power

    force = np.zeros_like(grid_velocity)
    traction = (stress[env, particle] @ gradient[..., None])[..., 0]
    np.add.at(force, (env, node), -volume[env, particle, None] * traction)
    heat = np.where(capacity > 0, work, 0)
    updated = temperature.copy()
    changed = heat != 0
    updated[changed] += heat[changed] / capacity[changed]
    return YieldFluid(flow, rate, shear, viscosity, stress, power, work, force, heat, updated)
