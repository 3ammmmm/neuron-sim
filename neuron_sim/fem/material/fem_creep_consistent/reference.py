"""Small-strain creep and constrained consistent-mass dynamics."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_creep_consistent.static import BINDING as BINDING
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.fem.core.fem_consistent_mass import reference as fem_consistent_mass
from neuron_sim.fem.material.fem_creep.reference import fem_creep


class FemCreepConsistent(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    creep_strain: np.ndarray
    elastic_strain: np.ndarray
    stress: np.ndarray
    dissipation: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray
    acceleration: np.ndarray
    inertia: np.ndarray
    reaction: np.ndarray
    free: np.ndarray
    fixed_valid: np.ndarray


def _assemble(tets, element_mass, nnode):
    matrix = np.zeros((len(element_mass), nnode, nnode), dtype=element_mass.dtype)
    block = (1 + np.eye(4, dtype=matrix.dtype)) / 20
    np.add.at(matrix, (slice(None), tets[:, :, None], tets[:, None, :]), element_mass[..., None, None] * block)
    return matrix


def _solve(matrix, free, rhs):
    """Keep static node capacity by replacing eliminated rows and columns with identity."""
    active = free.swapaxes(1, 2)
    reduced = np.where(active[..., :, None] & active[..., None, :], matrix[:, None], 0)
    nodes = np.arange(matrix.shape[1])
    reduced[..., nodes, nodes] += ~active
    size = len(matrix) * 3, len(nodes)
    lower, failed = _chol.factor(reduced.reshape(*size, len(nodes)))
    if failed.any():
        raise ValueError('nonpositive free mass pivot')
    load = np.where(free, rhs, 0).swapaxes(1, 2)
    return _chol.solve(lower, load.reshape(size)).reshape(active.shape).swapaxes(1, 2)


def fem_creep_consistent(
    reference, tets, density, bulk, shear, mobility, dt, substeps,
    position, velocity, external_force, creep_strain, valid=True, fixed=False, prescribed_velocity=0,
) -> FemCreepConsistent:
    """Advance one frame from entry positions, with positive scalar dt.

    Material parameters follow fem_creep (one per tet); density is scalar or
    per tet. Invalid (env, tet) slots freeze history and contribute nothing.
    Active parameters must be finite and nonnegative. Zero reference volume
    is rejected even if masked. Zero density removes inertia, not stiffness.

    Fixed and prescribed_velocity broadcast to (env, node, 3). Imposed axes
    use their exact end velocity; free massive axes solve Mff af = f - Mfc ac.
    Reaction is the force on nodes, Ma - f, only on massive fixed axes.
    Unsupported free axes retain both states. Prescribed axes always move.
    Feed position, velocity and creep_strain back together for the next step.
    """
    if position.shape != velocity.shape or external_force.shape != velocity.shape:
        raise ValueError('expected matching position, velocity and external force')
    if external_force.dtype != position.dtype or velocity.dtype != position.dtype:
        raise TypeError('states and forces must share dtype')
    if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive dt')
    step = position.dtype.type(dt)
    fixed = np.broadcast_to(fixed, position.shape)
    target = np.broadcast_to(np.asarray(prescribed_velocity, dtype=position.dtype), position.shape)
    prescribed = np.where(fixed, target - velocity, 0) / step
    density = np.broadcast_to(density, (len(tets),))
    mass = fem_consistent_mass.run(reference, tets, density, velocity, prescribed, valid, fixed)
    material = fem_creep(reference, tets, position, creep_strain, bulk, shear, mobility, dt, substeps, valid)
    matrix = _assemble(tets, mass.element_mass, len(reference))
    free = ~fixed & (matrix.diagonal(axis1=1, axis2=2) > 0)[..., None]
    force = material.nodal_force + external_force
    acceleration = prescribed + _solve(matrix, free, force - mass.inertia)
    inertia = matrix @ acceleration
    reaction = np.where(mass.fixed_valid, inertia - force, 0)
    next_velocity = np.where(fixed, target, np.where(free, velocity + step * acceleration, velocity))
    next_position = np.where(fixed | free, position + step * next_velocity, position)
    return FemCreepConsistent(next_position, next_velocity, *material, acceleration, inertia, reaction,
                              free, mass.fixed_valid)
