"""Unilateral spring-damper branches sharing lumped cable nodes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableNetwork(NamedTuple):
    tension: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    support_load: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def run(position, velocity, node_mass, edges, rest_length, stiffness, damping, external_force, dt,
        fixed=False) -> CableNetwork:
    """Advance (nenv, nnode, 3) states using static (nedge, 2) endpoint IDs.

    Branch parameters broadcast to (nenv, nedge). Only stretched branches
    transmit force; shortening can reduce tension but cannot cause compression.
    Mass, fixed and dt broadcast to (nenv, nnode), external_force to position.
    Fixed nodes retain their input states and may have zero mass. support_load
    is the total load transmitted to the support, reaction its opposite.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    nenv, nnode = position.shape[:2]
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean fixed mask')
    mass = np.broadcast_to(np.asarray(node_mass, dtype=dtype), fixed.shape)
    if not np.all(np.isfinite(mass) & (mass >= 0) & (fixed | (mass > 0))):
        raise ValueError('expected finite nonnegative mass, positive on free nodes')
    rest_length, stiffness, damping = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, len(edges)))
        for value in (rest_length, stiffness, damping)
    )
    if not np.all(np.isfinite(rest_length) & (rest_length > 0)):
        raise ValueError('rest_length must be finite and positive')
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (stiffness, damping)):
        raise ValueError('stiffness and damping must be finite and nonnegative')

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])
    rate = np.sum((velocity[:, end] - velocity[:, start]) * tangent, axis=-1)
    axial = stiffness * (length - rest_length) + damping * rate
    tension = np.where(length > rest_length, np.maximum(axial, 0), 0)
    force_start = tension[..., None] * tangent
    force_end = -force_start
    total = cable_nodal_force.run(edges, force_start, force_end, length > 0, nnode).node_force
    total += np.asarray(external_force, dtype=dtype)
    support = np.where(fixed[..., None], total, 0)
    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=~fixed)
    state = cable_node_step.run(position, velocity, total, inv_mass, 0, dt, True, fixed)
    return CableNetwork(tension, force_start, force_end, total, support, -support, state.position, state.velocity)
