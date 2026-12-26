"""One coupled axial and bending step for directed cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_axial_step import reference as cable_axial_step
from neuron_sim.cable.core.cable_bending import reference as cable_bending


class CableFullStep(NamedTuple):
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
        bending_stiffness, external_force, dt, edge_valid=True, node_valid=True, fixed=False,
        hinge_valid=True) -> CableFullStep:
    """Advance (nenv, nnode, 3) states once from forces at the input geometry.

    Static directed edges have at most one incoming and one outgoing edge
    per node. Rest length, axial stiffness, damping and edge_valid are per
    edge; bending stiffness and hinge_valid are per middle node. Rest positions
    and external force broadcast to the state shape. Other fields broadcast
    to (nenv, nnode). Invalid nodes disable incident edges and hinges.

    node_force includes external loads before constraints. reaction is the
    opposing force on fixed or zero-inverse-mass nodes, zero elsewhere.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected positions of shape (nenv, nnode, 3)')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    node_valid = np.broadcast_to(node_valid, position.shape[:2])
    fixed = np.broadcast_to(fixed, node_valid.shape)
    edge_valid = np.broadcast_to(edge_valid, (len(position), len(edges)))
    if any(mask.dtype != np.bool_ for mask in (node_valid, edge_valid, fixed)):
        raise ValueError('expected boolean masks')
    start, end = edges.T
    enabled = edge_valid & node_valid[:, start] & node_valid[:, end]
    bending = cable_bending.run(position, edges, rest_position, bending_stiffness, enabled, hinge_valid)
    loads = np.zeros_like(position)
    np.add(bending.node_force, np.asarray(external_force, dtype=position.dtype),
           out=loads, where=node_valid[..., None])
    inv_mass = np.asarray(inv_mass, dtype=position.dtype)
    step = cable_axial_step.run(position, velocity, inv_mass, edges, rest_length, stiffness, damping,
                               loads, dt, edge_valid, node_valid, fixed)
    constrained = node_valid & (fixed | (inv_mass == 0))
    reaction = np.where(constrained[..., None], -step.node_force, 0)
    return CableFullStep(step.tension, step.node_force, reaction, step.position, step.velocity)
