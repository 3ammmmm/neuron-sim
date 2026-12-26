"""Objective viscous twist and local heating of directed cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry
from neuron_sim.cable.core.cable_twist import reference as cable_twist


class CableTwistDissipation(NamedTuple):
    frame_valid: np.ndarray
    hinge_valid: np.ndarray
    relative_spin: np.ndarray
    hinge_torque: np.ndarray
    edge_torque: np.ndarray
    reaction: np.ndarray
    power: np.ndarray
    heat: np.ndarray
    next_omega: np.ndarray
    next_temperature: np.ndarray


def _hinges(edges, nnode):
    start, end = edges.T
    outgoing = np.full(nnode, -1, dtype=np.intp)
    outgoing[start] = np.arange(len(edges))
    visited = 0
    for root in np.setdiff1d(start, end):
        left = outgoing[root]
        while left >= 0:
            visited += 1
            node = end[left]
            right = outgoing[node]
            if right >= 0:
                yield node, left, right
            left = right
    if visited != len(edges):
        raise ValueError('expected open cable chains')


def run(position, edges, material, omega, damping, inv_inertia, temperature, heat_capacity, dt,
        fixed=False) -> CableTwistDissipation:
    """Advance local angular velocities at frozen geometry for dt seconds per environment.

    Positions (nenv, nnode, 3) and directed edges (nedge, 2) follow cable_twist.
    Material directors are in world coordinates. Edge omega (rad/s) uses local
    (director, binormal, tangent) components. Edge inverse inertia is isotropic;
    fixed or zero-mobility sections maintain their prescribed motion. Damping
    (Nm s), temperature and heat capacity (J/K) use node slots.

    The derivative of parallel-transport twist projects the world velocity
    difference onto (t_in + t_out)/(1 + t_in dot t_out). Entry hinge torque
    acts on the incoming edge, its negative on the outgoing edge. All torques
    are world vectors; reaction is the balancing support torque. Spin and
    positive loss power are also entry values. Integrate each hinge exactly
    in chain order (first-order splitting), depositing its work at that node.
    """
    edges = np.asarray(edges)
    bend = cable_bending_geometry.run(position, edges)
    tangent = bend.tangent
    nodes = position.shape[:2]
    sections = tangent.shape[:2]

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=position.dtype), shape)
        if not np.all(np.isfinite(array)):
            raise ValueError('expected finite input')
        return array

    material = field(material, tangent.shape)
    omega = field(omega, tangent.shape)
    damping = field(damping, nodes)
    inv_inertia = field(inv_inertia, sections)
    temperature = field(temperature, nodes)
    heat_capacity = field(heat_capacity, nodes)
    dt = field(dt, (len(position),))
    fixed = np.broadcast_to(fixed, sections)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    if np.any(damping < 0) or np.any(inv_inertia < 0) or np.any(dt < 0) or np.any(heat_capacity <= 0):
        raise ValueError('expected nonnegative damping, inverse inertia, dt and positive heat capacity')

    director, binormal, frame_valid = cable_twist._frame(tangent, material)
    frame = np.stack((director, binormal, tangent), axis=-2)
    world = np.einsum('...i,...ij->...j', omega, frame)
    mobility = np.where(fixed, 0, inv_inertia)
    hinge_valid = np.zeros(nodes, dtype=bool)
    spin = np.zeros_like(temperature)
    heat = np.zeros_like(temperature)
    torque = np.zeros_like(position)
    edge_torque = np.zeros_like(tangent)
    delta = np.zeros_like(world)
    dot = cable_twist._dot
    for node, left, right in _hinges(edges, nodes[1]):
        before, after = tangent[:, left], tangent[:, right]
        resolved = bend.direction_valid[:, node] | (dot(before, after) > 0)
        valid = frame_valid[:, left] & frame_valid[:, right] & resolved
        hinge_valid[:, node] = valid
        total = before + after
        norm2 = dot(total, total)
        axis = np.divide(2 * total, norm2[:, None], out=np.zeros_like(total), where=valid[:, None])
        spin[:, node] = dot(world[:, right] - world[:, left], axis)
        coefficient = damping[:, node]
        moment = (coefficient * spin[:, node])[:, None] * axis
        torque[:, node] = moment
        edge_torque[:, left] += moment
        edge_torque[:, right] -= moment

        rate = spin[:, node] + dot(delta[:, right] - delta[:, left], axis)
        response = (mobility[:, left] + mobility[:, right]) * dot(axis, axis)
        decay = coefficient * dt * response
        duration = np.divide(-np.expm1(-decay), response, out=coefficient * dt, where=response > 0)
        impulse = rate * duration
        heat[:, node] = impulse * rate * (1 + np.exp(-decay)) / 2
        delta[:, left] += (mobility[:, left] * impulse)[:, None] * axis
        delta[:, right] -= (mobility[:, right] * impulse)[:, None] * axis

    reaction = np.where((mobility == 0)[..., None], -edge_torque, 0)
    local_delta = np.einsum('...ij,...j->...i', frame, delta)
    next_omega = np.where(local_delta == 0, omega, omega + local_delta)
    next_temperature = np.where(heat == 0, temperature, temperature + heat / heat_capacity)
    return CableTwistDissipation(frame_valid, hinge_valid, spin, torque, edge_torque, reaction,
                                 damping * spin**2, heat, next_omega, next_temperature)
