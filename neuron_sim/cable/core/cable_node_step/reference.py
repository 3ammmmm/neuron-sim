"""Semi-implicit cable node update from the current frame's total force."""

from typing import NamedTuple

import numpy as np


class CableNodeStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    active: np.ndarray


def run(position, velocity, node_force, inv_mass, external_acceleration, dt, node_valid, fixed) -> CableNodeStep:
    """Advance matching (nenv, nnode, 3) states and loads without modifying inputs.

    External acceleration broadcasts to the vector shape. Inverse mass, dt
    and boolean masks broadcast to (nenv, nnode); use (nenv, 1) for per-env dt.
    Fixed, invalid and zero-step nodes retain both input vectors.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or not (velocity.shape == node_force.shape == position.shape):
        raise ValueError('expected matching position, velocity and force shapes (nenv, nnode, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or node_force.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states and forces')

    shape = position.shape[:2]
    node_valid = np.broadcast_to(node_valid, shape)
    fixed = np.broadcast_to(fixed, shape)
    if node_valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean node validity and fixed masks')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), shape)
    external_acceleration = np.broadcast_to(np.asarray(external_acceleration, dtype=dtype), position.shape)

    active = node_valid & ~fixed & (dt != 0)
    step = dt[active, None]
    acceleration = inv_mass[active, None] * node_force[active] + external_acceleration[active]
    next_velocity = velocity.copy()
    next_position = position.copy()
    next_velocity[active] += step * acceleration
    next_position[active] += step * next_velocity[active]
    return CableNodeStep(next_position, next_velocity, active)
