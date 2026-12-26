"""One axial spring-damper step on a cable graph."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableAxialStep(NamedTuple):
    tension: np.ndarray
    node_force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
        edge_valid=True, node_valid=True, fixed=False) -> CableAxialStep:
    """Advance (nenv, nnode, 3) states once using static (nedge, 2) endpoint IDs.

    Material parameters and edge_valid broadcast to (nenv, nedge); inverse
    mass, dt and node masks broadcast to (nenv, nnode). External force
    broadcasts to the state shape. Invalid nodes disable incident edges.
    Fixed or zero-inverse-mass nodes retain their loads and input states.
    Tension is signed (positive in extension); node_force includes external force.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape != velocity.shape:
        raise ValueError('expected matching states of shape (nenv, nnode, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    nenv, nnode = position.shape[:2]
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    edge_shape = (nenv, len(edges))
    edge_valid = np.broadcast_to(edge_valid, edge_shape)
    node_valid = np.broadcast_to(node_valid, (nenv, nnode))
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if any(mask.dtype != np.bool_ for mask in (edge_valid, node_valid, fixed)):
        raise ValueError('expected boolean masks')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), node_valid.shape)
    rest_length, stiffness, damping = (
        np.broadcast_to(np.asarray(value, dtype=dtype), edge_shape) for value in (rest_length, stiffness, damping)
    )
    if not np.all(np.isfinite(rest_length) & (rest_length > 0)):
        raise ValueError('rest_length must be finite and positive')
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (stiffness, damping, inv_mass)):
        raise ValueError('stiffness, damping and inverse mass must be finite and nonnegative')

    start, end = edges.T
    valid = edge_valid & node_valid[:, start] & node_valid[:, end]
    delta = np.zeros((*edge_shape, 3), dtype=dtype)
    np.subtract(position[:, end], position[:, start], out=delta, where=valid[..., None])
    length, tangent = _normalize(delta)
    valid &= length > 0
    relative = np.zeros_like(delta)
    np.subtract(velocity[:, end], velocity[:, start], out=relative, where=valid[..., None])
    rate = np.sum(relative * tangent, axis=-1)
    tension = np.multiply(stiffness, length - rest_length, out=np.zeros_like(length), where=valid)
    tension += damping * rate
    force = tension[..., None] * tangent
    node_force = cable_nodal_force.run(edges, force, -force, valid, nnode).node_force
    np.add(node_force, np.asarray(external_force, dtype=dtype), out=node_force, where=node_valid[..., None])
    state = cable_node_step.run(position, velocity, node_force, inv_mass, 0, dt, node_valid, fixed | (inv_mass == 0))
    return CableAxialStep(tension, node_force, state.position, state.velocity)
