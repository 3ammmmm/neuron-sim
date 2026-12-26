"""Tension-only standard linear solid on directed cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableViscoelastic(NamedTuple):
    tangent: np.ndarray
    extension: np.ndarray
    internal_extension: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def run(position, edges, rest_length, stiffness, transient_stiffness, relaxation_time,
        internal_extension, dt, edge_valid=True, fixed=False) -> CableViscoelastic:
    """Hold the current geometry for dt and return end-of-step loads and history.

    Positions are (nenv, nnode, 3), directed edges (nedge, 2). fixed broadcasts
    to (nenv, nnode); other inputs broadcast to (nenv, nedge). Feed the returned
    internal_extension back as history, in length units, initially zero.

    For positive-part extension x, history h obeys dh/dt = (x-h)/tau.
    Tension is max(0, stiffness*x + transient_stiffness*(x-h_new)).
    Slack and coincident segments recover toward zero with no force. Disabled
    segments freeze history and report zero geometry and load. Fixed nodes retain
    the total cable load and receive its opposite as the support reaction.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    shape = (len(position), len(edges))
    edge_valid = np.broadcast_to(edge_valid, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if edge_valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    def field(value, name, positive=False):
        array = np.broadcast_to(np.asarray(value, dtype=position.dtype), shape)
        if not np.all(np.isfinite(array) & (array > 0 if positive else array >= 0)):
            raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
        return array

    rest = field(rest_length, 'rest_length', positive=True)
    equilibrium = field(stiffness, 'stiffness')
    transient = field(transient_stiffness, 'transient_stiffness')
    tau = field(relaxation_time, 'relaxation_time', positive=True)
    history = field(internal_extension, 'internal_extension')
    step = field(dt, 'dt')

    start, end = edges.T
    delta = np.zeros((*shape, 3), dtype=position.dtype)
    np.subtract(position[:, end], position[:, start], out=delta, where=edge_valid[..., None])
    length, tangent = _normalize(delta)
    extension = np.maximum(length - rest, 0)
    exponent = -step / tau
    decay = np.exp(exponent)
    updated = np.where(edge_valid, decay * history - np.expm1(exponent) * extension, history)
    residual = decay * (extension - history)
    tension = np.maximum(equilibrium * extension + transient * residual, 0)
    force = tension[..., None] * tangent
    loads = cable_nodal_force.run(edges, force, -force, edge_valid, position.shape[1])
    reaction = np.where(fixed[..., None], -loads.node_force, 0)
    return CableViscoelastic(tangent, extension, updated, tension, loads.node_force, reaction)
