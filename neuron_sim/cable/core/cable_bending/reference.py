"""Elastic bending of directed cable chains, indexed by hinge node."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry import reference as geometry

BEND_DIRECTION_FLOOR = 2. ** -6


class CableBending(NamedTuple):
    energy: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    hinge_valid: np.ndarray


def run(position, edges, rest_position, stiffness, edge_valid=True, hinge_valid=True) -> CableBending:
    """Return hinge energies (J), three regularized forces and assembled loads (N).

    For incoming/outgoing unit tangents u,v, integrated curvature c = |v-u|
    is dimensionless. E = stiffness * (c-c_rest)^2 / 2, with stiffness in J.
    Length changes alone cost nothing. Below BEND_DIRECTION_FLOOR, taper
    the direction to zero: a straight hinge has no preferred bending plane
    even when its rest curvature is nonzero. Keep the energy diagnostic intact.

    Positions (m) have shape (nenv, nnode, 3); rest positions broadcast to
    that shape. Directed edges are static (nedge, 2). Masks and stiffness
    broadcast over environments and their respective edge or node axis.
    All hinge fields use the middle node's slot. Missing, disabled or zero
    length edges in either configuration disable the hinge, including energy.
    """
    current = geometry.run(position, edges)
    rest = geometry.run(np.broadcast_to(np.asarray(rest_position, dtype=position.dtype), position.shape), edges)
    shape = position.shape[:2]
    stiffness = np.broadcast_to(np.asarray(stiffness, dtype=position.dtype), shape)
    if not np.all(np.isfinite(stiffness) & (stiffness >= 0)):
        raise ValueError('stiffness must be finite and nonnegative')
    edge_valid = np.broadcast_to(edge_valid, current.edge_valid.shape)
    hinge_valid = np.broadcast_to(hinge_valid, shape)
    if edge_valid.dtype != np.bool_ or hinge_valid.dtype != np.bool_:
        raise ValueError('expected boolean validity masks')

    start, end = edges.T
    incoming = np.full(shape[1], -1, dtype=np.intp)
    outgoing = np.full_like(incoming, -1)
    incoming[end] = outgoing[start] = np.arange(len(edges))
    middle = np.flatnonzero((incoming >= 0) & (outgoing >= 0))
    left, right = incoming[middle], outgoing[middle]
    active = edge_valid & current.edge_valid & rest.edge_valid
    valid = np.zeros(shape, dtype=bool)
    valid[:, middle] = hinge_valid[:, middle] & active[:, left] & active[:, right]

    before, after = current.tangent[:, left], current.tangent[:, right]
    delta = after - before
    curvature = np.hypot.reduce(delta, axis=-1)
    direction = delta / np.maximum(curvature, BEND_DIRECTION_FLOOR)[..., None]
    rest_curvature = np.hypot.reduce(rest.tangent[:, right] - rest.tangent[:, left], axis=-1)
    change = np.where(valid[:, middle], curvature - rest_curvature, 0)
    moment = stiffness[:, middle] * change
    energy = np.zeros(shape, dtype=position.dtype)
    energy[:, middle] = 0.5 * moment * change
    gradient = moment[..., None] * direction

    def endpoint(tangent, edge):
        transverse = gradient - tangent * np.sum(tangent * gradient, axis=-1, keepdims=True)
        force = np.zeros_like(position)
        length = current.edge_length[:, edge, None]
        force[:, middle] = np.divide(-transverse, length, out=np.zeros_like(transverse), where=length > 0)
        return force

    force_start = endpoint(before, left)
    force_end = endpoint(after, right)
    force_middle = -(force_start + force_end)
    node_force = force_middle.copy()
    node_force[:, start[left]] += force_start[:, middle]
    node_force[:, end[right]] += force_end[:, middle]
    return CableBending(energy, force_start, force_middle, force_end, node_force, valid)
