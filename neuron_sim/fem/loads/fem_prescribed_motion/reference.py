"""Axis-wise prescribed motion and support loads for lumped FEM nodes."""

from typing import NamedTuple

import numpy as np


class FemPrescribedMotion(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    constraint_impulse: np.ndarray
    reaction: np.ndarray
    support_force: np.ndarray
    support_moment: np.ndarray


def fem_prescribed_motion(
    mass, position, velocity, internal_force, external_force, constrained, target_position, support_id, nsupport, dt,
) -> FemPrescribedMotion:
    """Advance (env, node, 3) states by semi-implicit Euler or to the target.

    Mass and integer support IDs broadcast to (env, node), dt to (env,),
    boolean constraints and targets to position.shape. Only constrained
    nodes need an ID in [0, nsupport). Impulse and reaction act on nodes;
    (env, support, 3) loads act on supports, with moments about the world
    origin evaluated at step-entry positions, like the applied forces.
    """
    vectors = velocity, internal_force, external_force
    if position.ndim != 3 or position.shape[-1] != 3 or any(vec.shape != position.shape for vec in vectors):
        raise ValueError('expected matching states and forces (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(vec.dtype != dtype for vec in vectors):
        raise TypeError('states and forces must share a float32 or float64 dtype')
    nenv, nnode = position.shape[:2]
    mass = np.broadcast_to(np.asarray(mass, dtype=dtype), (nenv, nnode))[..., None]
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))[:, None, None]
    if np.any(~np.isfinite(mass) | (mass <= 0)) or np.any(~np.isfinite(step) | (step <= 0)):
        raise ValueError('mass and dt must be finite and positive')
    constrained = np.broadcast_to(constrained, position.shape)
    target = np.broadcast_to(np.asarray(target_position, dtype=dtype), position.shape)
    support_id = np.broadcast_to(support_id, (nenv, nnode))
    if constrained.dtype != np.bool_ or support_id.dtype.kind not in 'iu':
        raise TypeError('expected boolean constraints and integer support IDs')
    env, node = np.nonzero(constrained.any(axis=-1))
    support = support_id[env, node]
    if np.any(support < 0) or np.any(support >= nsupport):
        raise IndexError('constrained node support ID out of bounds')

    load_impulse = step * (internal_force + external_force)
    free_velocity = velocity + load_impulse / mass
    next_velocity = np.where(constrained, (target - position) / step, free_velocity)
    next_position = np.where(constrained, target, position + step * free_velocity)
    impulse = np.where(constrained, mass * (next_velocity - velocity) - load_impulse, 0)
    reaction = impulse / step

    support_force = np.zeros((nenv, nsupport, 3), dtype=dtype)
    support_moment = np.zeros_like(support_force)
    force = -reaction[env, node]
    np.add.at(support_force, (env, support), force)
    np.add.at(support_moment, (env, support), np.cross(position[env, node], force))
    return FemPrescribedMotion(next_position, next_velocity, impulse, reaction, support_force, support_moment)
