"""Coupled axial and torsional response of directed cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from neuron_sim.cable.core.cable_twist.reference import _dot, _frame


class ExtensionTwist(NamedTuple):
    edge_valid: np.ndarray
    strain: np.ndarray
    twist: np.ndarray
    energy: np.ndarray
    axial_force: np.ndarray
    torque: np.ndarray
    node_force: np.ndarray
    section_torque: np.ndarray
    reaction_force: np.ndarray
    reaction_torque: np.ndarray


def run(position, edges, material, rest_length, axial_stiffness, torsional_stiffness,
        coupling, rest_twist=0, edge_valid=True, fixed=False) -> ExtensionTwist:
    """Evaluate loads at independent length and section-spin coordinates.

    Positions and material directors are (nenv, nnode, 3); directors broadcast.
    Each directed edge projects both directors onto its own normal plane.
    Twist is the signed principal angle relative to rest_twist (radians).
    With strain e and twist per rest length k, energy per rest length is
    (EA e² + 2 B e k + GJ k²)/2. Material data and validity broadcast to
    (nenv, nedge). Collapsed edges and undefined projections give no response.

    Positive axial force and torque act along the tangent at the start and
    oppositely at the end. Node loads include fixed nodes; fixed broadcasts
    to (nenv, nnode) and reactions balance the assembled loads there.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions (nenv, nnode, 3)')
    material = np.broadcast_to(np.asarray(material, dtype=dtype), position.shape)
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (nedge, 2)')
    nenv, nnode = position.shape[:2]
    if np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    shape = (nenv, len(edges))
    edge_valid = np.broadcast_to(edge_valid, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if edge_valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    parameters = (rest_length, axial_stiffness, torsional_stiffness, coupling, rest_twist)
    fields = [np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in parameters]
    rest_length, axial, torsional, coupling, rest_twist = fields
    if not all(np.isfinite(value).all() for value in fields) or np.any(rest_length <= 0):
        raise ValueError('expected finite parameters and positive rest length')
    if np.any(axial <= 0) or np.any(torsional <= 0) or np.any(coupling**2 >= axial * torsional):
        raise ValueError('expected positive definite extension-twist stiffness')

    start, end = edges.T
    length, tangent = _normalize(position[:, end] - position[:, start])
    first, _, first_valid = _frame(tangent, material[:, start])
    last, _, last_valid = _frame(tangent, material[:, end])
    valid = edge_valid & (length > 0) & first_valid & last_valid
    angle = np.arctan2(_dot(tangent, np.cross(first, last)), _dot(first, last)) - rest_twist
    angle = np.where(np.abs(angle) > np.pi, np.arctan2(np.sin(angle), np.cos(angle)), angle)
    twist = np.where(valid, angle, 0)
    strain = np.where(valid, (length - rest_length) / rest_length, 0)
    rate = twist / rest_length
    axial_force = axial * strain + coupling * rate
    torque = torsional * rate + coupling * strain
    energy = 0.5 * rest_length * (strain * axial_force + rate * torque)

    def assemble(load):
        vector = load[..., None] * tangent
        total = cable_nodal_force.run(edges, vector, -vector, valid, nnode).node_force
        return total, np.where(fixed[..., None], -total, 0)

    node_force, reaction_force = assemble(axial_force)
    section_torque, reaction_torque = assemble(torque)
    return ExtensionTwist(valid, strain, twist, energy, axial_force, torque, node_force,
                          section_torque, reaction_force, reaction_torque)
