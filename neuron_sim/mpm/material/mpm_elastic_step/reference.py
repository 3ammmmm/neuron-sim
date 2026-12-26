"""One explicit elastic PIC step on a Cartesian grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter


class ParticleState(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    deformation_gradient: np.ndarray


class ElasticStep(NamedTuple):
    state: ParticleState
    volume_ratio: np.ndarray
    volume: np.ndarray
    velocity_gradient: np.ndarray
    material_valid: np.ndarray
    flipped: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    internal_force: np.ndarray
    free_velocity: np.ndarray
    grid_velocity: np.ndarray
    impulse: np.ndarray
    reaction: np.ndarray


def _stencil(position, valid, origin, spacing, shape):
    dtype = position.dtype
    last = np.asarray(shape, dtype=np.intp) - 1
    upper = origin + last.astype(dtype) * spacing
    active = valid & ((position >= origin) & (position <= upper)).all(axis=-1)
    point = np.where(active[..., None], position, origin)
    coord = np.where(point == upper, last.astype(dtype), (point - origin) / spacing)
    base = np.minimum(np.floor(coord).astype(np.intp), last - 1)
    fraction = np.minimum(coord - base.astype(dtype), 1)
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    index = np.ravel_multi_index(np.moveaxis(base[..., None, :] + corners, -1, 0), shape)
    factors = np.where(corners, fraction[..., None, :], 1 - fraction[..., None, :])
    slope = (2 * corners - 1).astype(dtype) / spacing
    gradient = slope * factors[..., [1, 2, 0]] * factors[..., [2, 0, 1]]
    return active, index, factors.prod(axis=-1), gradient


def mpm_elastic_step(state, mass, valid, reference_volume, lame_lambda, shear_modulus,
                     origin, spacing, grid_shape, gravity, dt, external_force=0, boundary=None):
    """Advance (env, particle) state; pass result.state directly to the next step.

    Use particle-to-grid geometry and particle arrays, with F shaped (env, particle, 3, 3).
    Reference volume and moduli broadcast over mass. Volume is derived from
    committed F, never substituted for reference volume in the next scatter.
    Outside/disabled particles retain state. Material validity is for old F.

    Nodes are flat, z fastest. grid_momentum is pre-force; external_force (N)
    broadcasts to (env, node, 3), excluding shared gravity. dt is scalar (s).
    boundary supplies grid-boundary plane keyword arrays in grid precision. Reaction
    is an impulse on the planes, not an additional force on the particles.
    """
    position, velocity, deformation = state
    dtype = position.dtype
    if deformation.shape != (*mass.shape, 3, 3) or deformation.dtype != dtype:
        raise ValueError('expected a 3x3 deformation gradient per particle in particle precision')
    grid_mass, momentum = mpm_particle_grid.run(position, mass, velocity, valid, origin, spacing, grid_shape)
    nnode = np.prod(grid_shape)
    grid_mass = grid_mass.reshape(len(mass), nnode)
    momentum = momentum.reshape(len(mass), nnode, 3)
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    active, index, weight, gradient = _stencil(position, valid, origin, spacing, grid_shape)
    neighbors = np.broadcast_to(active[..., None], index.shape)
    reference_volume = np.asarray(reference_volume, dtype=dtype)
    _, _, _, internal, material_valid = mpm_stress_scatter(
        deformation, reference_volume, lame_lambda, shear_modulus, index, gradient, active, neighbors, nnode)
    force = internal + np.asarray(external_force, dtype=dtype)
    dt = dtype.type(dt)
    free = mpm_grid_update(grid_mass, momentum, force, np.asarray(gravity, dtype=dtype), dt)
    if boundary is None:
        constrained = free
        impulse = np.zeros_like(free)
        reaction = np.zeros((len(mass), 0, 3), dtype=dtype)
    else:
        nodes = origin + np.indices(grid_shape, dtype=dtype).reshape(3, nnode).T * spacing
        _, constrained, impulse, reaction = mpm_grid_boundary(
            np.broadcast_to(nodes, free.shape), grid_mass, grid_mass[..., None] * free, **boundary)

    recovered = mpm_grid_to_particle(constrained, index, weight, active, neighbors)
    advanced = mpm_particle_advection(position, recovered, dt, active)
    rate, updated, ratio, _, flipped = mpm_deformation_update(
        constrained, index, gradient, deformation, dt, active, neighbors)
    next_state = ParticleState(advanced, np.where(active[..., None], recovered, velocity), updated)
    return ElasticStep(next_state, ratio, reference_volume * ratio, rate, material_valid, flipped,
                       grid_mass, momentum, internal, free, constrained, impulse, reaction)
