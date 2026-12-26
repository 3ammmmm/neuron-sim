"""Irreversible, tension-driven creep of directed cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableAxialCreep(NamedTuple):
    length: np.ndarray
    trial_tension: np.ndarray
    permanent_extension: np.ndarray
    rest_length: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def run(position, edges, reference_length, stiffness, creep_rate, permanent_extension, dt,
        edge_valid=True, fixed=False) -> CableAxialCreep:
    """Advance history exactly at fixed geometry and return end-of-step loads.

    position is (nenv, nnode, 3), edges (nedge, 2). fixed broadcasts to
    (nenv, nnode); material, history, dt and edge_valid to (nenv, nedge).
    Feed back permanent_extension p (initially zero), not rest_length.
    With length L and original length R, dp/dt = creep_rate * tension,
    tension = stiffness * max(L - R - p, 0). Slack and disabled edges keep
    p without applying force. Fixed nodes retain load and receive its opposite.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    shape = (len(position), len(edges))
    enabled = np.broadcast_to(edge_valid, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if enabled.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    def field(value):
        array = np.broadcast_to(np.asarray(value, dtype=position.dtype), shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative material, history and time step')
        return array

    reference = field(reference_length)
    if np.any(reference == 0):
        raise ValueError('reference_length must be positive')
    spring = field(stiffness)
    rate = field(creep_rate)
    history = field(permanent_extension)
    step = field(dt)

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])
    stretch = np.where(enabled, np.maximum(length - (reference + history), 0), 0)
    trial = spring * stretch
    exponent = -spring * rate * step
    updated = history - stretch * np.expm1(exponent)
    tension = trial * np.exp(exponent)
    force = tension[..., None] * tangent
    loads = cable_nodal_force.run(edges, force, -force, enabled, position.shape[1])
    reaction = np.where(fixed[..., None], -loads.node_force, 0)
    return CableAxialCreep(length, trial, updated, reference + updated, tension, loads.node_force, reaction)
