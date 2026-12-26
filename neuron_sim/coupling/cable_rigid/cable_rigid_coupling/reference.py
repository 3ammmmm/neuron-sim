"""Two-way coupling of cable ends to body-local anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_full_step import reference as cable_full_step
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.primitives.vector_math import reference as _math


class CableRigidStep(NamedTuple):
    cable: cable_full_step.CableFullStep
    body_force: np.ndarray
    body_torque: np.ndarray
    body: maximal_free_motion.FreeMotionResult


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
        bending_stiffness, external_force, body_id, anchor, xpos, xquat, body_velocity, omega,
        mass, inertia, force, torque, gravity, dt, edge_valid=True, node_valid=True, fixed=False,
        hinge_valid=True, body_fixed=False) -> CableRigidStep:
    """Advance cable_full_step chains and maximal_free_motion bodies with a shared per-environment dt.

    Integer body_id broadcasts to (nenv, nnode): -1 means unbound, otherwise
    a valid chain end follows one body, overriding node fixed and inv_mass.
    Its mass/inertia belong to that body, not a second particle. Invalid
    nodes stay inactive. Anchor is a COM-relative local vector per node.
    Gravity acts on bodies; cable external_force includes any nodal weight.

    body_force and body_torque are cable-only world loads about each initial
    COM, including on supports, before adding independent force and torque.
    The opposite endpoint load is in cable.reaction. Both states are final.
    """
    if position.dtype != xpos.dtype or position.shape[0] != xpos.shape[0]:
        raise ValueError('expected matching cable and body precision and environment count')
    nodes = position.shape[:2]
    owner = np.broadcast_to(body_id, nodes)
    if owner.dtype.kind not in 'iu' or np.any(owner < -1) or np.any(owner >= xpos.shape[1]):
        raise ValueError('expected body indices or -1')
    valid = np.broadcast_to(node_valid, nodes)
    fixed = np.broadcast_to(fixed, nodes)
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean node masks')
    bound = valid & (owner >= 0)
    env, node = np.nonzero(bound)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if np.any(np.isin(node, edges[:, 0]) == np.isin(node, edges[:, 1])):
        raise ValueError('only chain ends can be bound')
    body = env, owner[env, node]
    local = np.broadcast_to(np.asarray(anchor, dtype=position.dtype), position.shape)[env, node]
    dt = np.broadcast_to(np.asarray(dt, dtype=position.dtype), (nodes[0],))

    def bind(points, speeds, center, quat, linear, spin):
        arm = _math.rotate(local, quat[body])
        points[env, node] = center[body] + arm
        speeds[env, node] = linear[body] + np.cross(spin[body], arm)
        return arm

    points, speeds = position.copy(), velocity.copy()
    arm = bind(points, speeds, xpos, xquat, body_velocity, omega)
    cable = cable_full_step.run(points, speeds, inv_mass, edges, rest_length, stiffness, damping,
                               rest_position, bending_stiffness, external_force, dt[:, None],
                               edge_valid, valid, fixed | bound, hinge_valid)
    load = cable.node_force[env, node]
    body_force = np.zeros_like(xpos)
    body_torque = np.zeros_like(xpos)
    np.add.at(body_force, body, load)
    np.add.at(body_torque, body, np.cross(arm, load))
    motion = maximal_free_motion.run(xpos, xquat, body_velocity, omega, mass, inertia,
                                     force + body_force, torque + body_torque, gravity, dt, body_fixed)
    bind(cable.position, cable.velocity, motion.xpos, motion.xquat, motion.velocity, motion.omega)
    return CableRigidStep(cable, body_force, body_torque, motion)
