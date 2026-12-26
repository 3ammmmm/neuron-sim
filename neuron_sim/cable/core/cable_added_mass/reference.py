"""Lumped transverse added mass for piecewise straight cables."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableAddedMass(NamedTuple):
    added_mass: np.ndarray
    acceleration: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    fluid_reaction: np.ndarray


def run(position, velocity, edges, node_mass, node_force, fluid_acceleration, fluid_density,
        area, immersion, dt, fixed=False, enabled=True) -> CableAddedMass:
    """Advance (nenv, nnode, 3) states under external force and fluid acceleration.

    Density, displaced area, immersion fraction and enabled broadcast to
    (nenv, nedge) for static (nedge, 2) edges. Each endpoint gets half the
    submerged displaced mass in the transverse plane. Mass, fixed and dt
    broadcast to (nenv, nnode); both vector loads broadcast to position.
    Fixed nodes retain their state but still exert a reaction on the fluid.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    if velocity.shape != position.shape or velocity.dtype != dtype:
        raise ValueError('velocity must match position shape and dtype')
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])
    fixed = np.broadcast_to(fixed, position.shape[:2])
    enabled = np.broadcast_to(enabled, length.shape)
    if fixed.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise ValueError('fixed and enabled must be boolean masks')
    mass = field(node_mass, fixed.shape)
    if not np.all(np.isfinite(mass) & (mass >= 0) & (fixed | (mass > 0))):
        raise ValueError('expected finite nonnegative mass, positive on free nodes')
    density, area, immersion = (field(value, length.shape) for value in (fluid_density, area, immersion))
    for value in (density, area, immersion):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative fluid parameters')
    if np.any(immersion > 1):
        raise ValueError('immersion must not exceed one')

    identity = np.eye(3, dtype=dtype)
    transverse = identity - tangent[..., :, None] * tangent[..., None, :]
    half_mass = np.where(enabled, length * density * area * immersion / 2, 0)
    added = np.zeros((*fixed.shape, 3, 3), dtype=dtype)
    np.add.at(added, (slice(None), edges), (half_mass[..., None, None] * transverse)[:, :, None])

    flow = field(fluid_acceleration, position.shape)
    force = field(node_force, position.shape)
    wet = ~fixed & np.any(added != 0, axis=(-2, -1))
    acceleration = np.divide(force, mass[..., None], out=np.zeros_like(position), where=(~fixed & ~wet)[..., None])
    matrix = added[wet] + mass[wet, None, None] * identity
    rhs = force[wet] + (added[wet] @ flow[wet, :, None])[..., 0]
    lower, failed = _chol.factor(matrix)
    if np.any(failed):
        raise ValueError('effective node mass is not positive definite')
    acceleration[wet] = _chol.solve(lower, rhs)
    reaction = (added @ (acceleration - flow)[..., None])[..., 0]
    step = cable_node_step.run(position, velocity, acceleration, 1, 0, dt, True, fixed)
    return CableAddedMass(added, acceleration, step.velocity, step.position, reaction)
