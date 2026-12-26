"""Anisotropic linear fluid drag on piecewise straight cables."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableDrag(NamedTuple):
    edge_force: np.ndarray
    node_force: np.ndarray
    dissipation_power: np.ndarray


def run(position, velocity, edges, flow, axial_drag, transverse_drag) -> CableDrag:
    """Integrate drag per current length using linear nodal velocity and flow.

    Position and velocity are (nenv, nnode, 3); fluid velocity broadcasts to
    that shape. Static edges are (nedge, 2). Nonnegative coefficients broadcast
    to (nenv, nedge) and multiply the respective cable-minus-fluid velocities.
    Forces act on the cable. Power lost to relative motion is positive per edge.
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

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), length.shape)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('drag coefficients must be finite and nonnegative')
        return field

    relative = (velocity - np.broadcast_to(np.asarray(flow, dtype=dtype), position.shape))[:, edges]
    tangent = tangent[:, :, None, :]
    axial = np.sum(relative * tangent, axis=-1, keepdims=True) * tangent
    transverse = relative - axial
    parallel, normal = coefficient(axial_drag), coefficient(transverse_drag)
    load = -(parallel[..., None, None] * axial + normal[..., None, None] * transverse)
    forces = length[..., None, None] * (load + load.sum(axis=2, keepdims=True)) / 6
    nodes = cable_nodal_force.run(edges, forces[:, :, 0], forces[:, :, 1], length > 0, position.shape[1])

    def squared_integral(component):
        squares = np.sum(component**2, axis=(2, 3)) + np.sum(component.sum(axis=2)**2, axis=-1)
        return length * squares / 6

    power = parallel * squared_integral(axial) + normal * squared_integral(transverse)
    return CableDrag(forces.sum(axis=2), nodes.node_force, power)
