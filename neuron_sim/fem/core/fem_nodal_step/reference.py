"""Assemble tetrahedral loads and advance free nodes by semi-implicit Euler."""

from typing import NamedTuple

import numpy as np


class FemNodalStep(NamedTuple):
    internal_force: np.ndarray
    total_force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def fem_nodal_step(tets, element_force, valid, external_force, inv_mass, fixed, position, velocity, dt) -> FemNodalStep:
    """Scatter (env, tet, 4, 3) forces in tets row order to (env, node, 3).

    Valid broadcasts to (env, tet); inv_mass, fixed and dt broadcast to
    (env, node). Fixed nodes retain both input vectors. Their total force
    includes internal and external loads but excludes the support reaction,
    which is the negative of that total for a stationary support.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or not (position.shape == velocity.shape == external_force.shape):
        raise ValueError('expected matching position, velocity and external force (env, node, 3)')
    nenv, nnode = position.shape[:2]
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= nnode):
        raise IndexError('tetrahedron node index out of bounds')
    if element_force.shape != (nenv, len(tets), 4, 3):
        raise ValueError('expected element force (env, tet, 4, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        array.dtype != dtype for array in (velocity, external_force, element_force)
    ):
        raise TypeError('states and forces must share a float32 or float64 dtype')
    valid = np.broadcast_to(valid, element_force.shape[:2])
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean valid and fixed masks')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), (nenv, nnode))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv, nnode))

    internal_force = np.zeros_like(position)
    env, elem = np.nonzero(valid)
    np.add.at(internal_force, (env[:, None], tets[elem]), element_force[env, elem])
    total_force = internal_force + external_force

    free = ~fixed & (dt != 0)
    step = dt[free, None]
    next_velocity = velocity.copy()
    next_position = position.copy()
    next_velocity[free] += step * (inv_mass[free, None] * total_force[free])
    next_position[free] += step * next_velocity[free]
    return FemNodalStep(internal_force, total_force, next_position, next_velocity)
