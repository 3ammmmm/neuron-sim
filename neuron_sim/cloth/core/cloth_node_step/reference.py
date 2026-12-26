"""Assemble cloth loads and commit one semi-implicit Euler step."""

from typing import NamedTuple

import numpy as np


class ClothNodeStep(NamedTuple):
    total_force: np.ndarray
    reaction: np.ndarray
    velocity: np.ndarray
    position: np.ndarray


def cloth_node_step(
    triangles, triangle_force, hinges, bending_force, external_force, mass,
    position, velocity, fixed, target_position, dt, damping=0.0, target_velocity=0.0,
) -> ClothNodeStep:
    """Advance matching float32/64 node vectors (env, node, 3).

    Static triangle and hinge rows index 3 and 4 nodes respectively, in
    the same order as their forces (env, element, corner, 3). Hinge rows
    list the shared edge first, then the two opposite vertices.

    Mass, fixed, dt and damping broadcast to (env, node). Total load includes
    external force once and linear drag -damping * input velocity. Reaction
    balances that load on fixed nodes only; it excludes prescribed impulses.
    Fixed nodes copy independent position and velocity targets (broadcast
    to node vectors), even at dt=0. Moving a target alone gives zero velocity.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or not (velocity.shape == position.shape == external_force.shape):
        raise ValueError('expected matching node vectors (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        array.dtype != dtype for array in (velocity, external_force, triangle_force, bending_force)
    ):
        raise TypeError('states and forces must share a float32 or float64 dtype')
    shape = position.shape[:2]
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected a boolean fixed mask')
    mass = np.broadcast_to(np.asarray(mass, dtype=dtype), shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), shape)
    damping = np.broadcast_to(np.asarray(damping, dtype=dtype), shape)
    free = ~fixed
    if not np.all(mass[free] > 0):
        raise ValueError('free nodes require positive mass')

    total = external_force - damping[..., None] * velocity
    for nodes, force, width in ((triangles, triangle_force, 3), (hinges, bending_force, 4)):
        if nodes.ndim != 2 or nodes.shape[1] != width or nodes.dtype.kind not in 'iu':
            raise ValueError(f'expected integer topology (element, {width})')
        if np.any(nodes < 0) or np.any(nodes >= shape[1]):
            raise IndexError('cloth node index out of bounds')
        if force.shape != (shape[0], len(nodes), width, 3):
            raise ValueError('force must match topology and environment count')
        np.add.at(total, (slice(None), nodes), force)

    reaction = np.where(fixed[..., None], -total, 0)
    next_velocity = np.broadcast_to(np.asarray(target_velocity, dtype=dtype), position.shape).copy()
    next_position = np.broadcast_to(np.asarray(target_position, dtype=dtype), position.shape).copy()
    step = dt[free, None]
    free_velocity = velocity[free] + step * (total[free] / mass[free, None])
    next_velocity[free] = free_velocity
    next_position[free] = position[free] + step * free_velocity
    return ClothNodeStep(total, reaction, next_velocity, next_position)
