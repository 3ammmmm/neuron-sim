"""Unilateral axial cable response with irreversible stretch and linear hardening."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class PlasticStretch(NamedTuple):
    length: np.ndarray
    trial_tension: np.ndarray
    yielded: np.ndarray
    plastic_stretch: np.ndarray
    rest_length: np.ndarray
    elastic_stretch: np.ndarray
    tension: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    no_response: np.ndarray


def run(position, edges, reference_length, stiffness, yield_tension, hardening,
        plastic_stretch, valid=True) -> PlasticStretch:
    """Evaluate directed edges at prescribed (nenv, nnode, 3) positions.

    Edge parameters and history broadcast to (nenv, nedge). Feed only the
    returned plastic_stretch back as history, keeping reference_length fixed.
    Both stiffness and hardening are force per length. The yield threshold
    is yield_tension + hardening * plastic_stretch; equality is elastic.
    Disabled, coincident and zero-stiffness edges keep history without load.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    shape = (len(position), len(edges))
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    reference_length, stiffness, yield_tension, hardening, history = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (reference_length, stiffness, yield_tension, hardening, plastic_stretch)
    )
    for value in (reference_length, stiffness, yield_tension, hardening, history):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative material parameters and history')
    if np.any(reference_length == 0):
        raise ValueError('reference_length must be positive')

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])
    active = valid & (length > 0) & (stiffness > 0)
    trial = np.where(active, stiffness * np.maximum(length - (reference_length + history), 0), 0)
    limit = yield_tension + hardening * history
    yielded = trial > limit
    increment = np.divide(trial - limit, stiffness + hardening, out=np.zeros_like(length), where=yielded)
    updated = history + increment
    rest_length = reference_length + updated
    can_carry_load = active & ((yield_tension > 0) | (hardening > 0))
    elastic = np.where(can_carry_load, np.maximum(length - rest_length, 0), 0)
    tension = stiffness * elastic
    force_start = tension[..., None] * tangent
    force_end = -force_start
    loads = cable_nodal_force.run(edges, force_start, force_end, active, position.shape[1])
    return PlasticStretch(length, trial, yielded, updated, rest_length, elastic, tension,
                          force_start, force_end, loads.node_force, ~active)
