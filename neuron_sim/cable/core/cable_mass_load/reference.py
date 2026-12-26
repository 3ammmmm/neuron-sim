"""Lumped cable mass and consistent distributed forces on directed edges."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force


class CableMassLoad(NamedTuple):
    node_mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    distributed_force: np.ndarray
    node_force: np.ndarray
    support_load: np.ndarray


def run(reference_position, position, edges, density, edge_load=0, endpoint_load=0, acceleration=0, fixed=False):
    """Integrate over static (nedge, 2) connectivity and (nenv, nnode, 3) positions.

    Reference positions broadcast to position.shape. Density per reference length
    broadcasts to (nenv, nedge), or use (nenv, nedge, 2) for linear start/end
    densities. Loads per current length add a constant (nenv, nedge, 3) term
    and linear (nenv, nedge, 2, 3) endpoint values, both broadcastable.
    Acceleration is uniform per environment (nenv, 3); fixed broadcasts to
    (nenv, nnode). Fixed nodes retain mass and total node_force; support_load
    is the load transmitted to the support, not its opposing reaction.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    nenv, nnode = position.shape[:2]
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean fixed mask')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    reference = field(reference_position, position.shape)
    start, end = edges.T
    rest_length = np.hypot.reduce(reference[:, end] - reference[:, start], axis=-1)
    length = np.hypot.reduce(position[:, end] - position[:, start], axis=-1)
    shape = length.shape
    if np.ndim(density) < 3:
        density = field(density, shape)[..., None]
    density = field(density, (*shape, 2))
    if not np.all(np.isfinite(density) & (density >= 0)):
        raise ValueError('density must be finite and nonnegative')

    mass = np.zeros((nenv, nnode), dtype=dtype)
    endpoint_mass = rest_length[..., None] * (density + density.sum(axis=2, keepdims=True)) / 6
    np.add.at(mass, (slice(None), edges), endpoint_mass)
    inv_mass = np.divide(1, mass, out=np.zeros_like(mass), where=(mass > 0) & ~fixed)
    body = mass[..., None] * field(acceleration, (nenv, 3))[:, None]

    load = field(endpoint_load, (*shape, 2, 3)) + field(edge_load, (*shape, 3))[:, :, None]
    forces = length[..., None, None] * (load + load.sum(axis=2, keepdims=True)) / 6
    distributed = cable_nodal_force.run(edges, forces[:, :, 0], forces[:, :, 1], length > 0, nnode).node_force
    total = body + distributed
    return CableMassLoad(mass, inv_mass, body, distributed, total, np.where(fixed[..., None], total, 0))
