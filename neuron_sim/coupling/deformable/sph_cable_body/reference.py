"""Simultaneous SPH drag, axial cable and rigid anchor substep."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core.cable_axial_step import reference as cable_axial_step
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.coupling.deformable.sph_cable_exchange.reference import sph_cable_exchange
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


class CableBodyStep(NamedTuple):
    sample_pos: np.ndarray
    sample_vel: np.ndarray
    tangent: np.ndarray
    fluid_vel: np.ndarray
    segment_force: np.ndarray
    particle_force: np.ndarray
    drag_force: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    body: maximal_free_motion.FreeMotionResult


def run(pos, vel, mass, density, valid, position, velocity, inv_mass, edges, rest_length, stiffness,
        damping, smoothing_length, axial_drag, transverse_drag, body_id, anchor, xpos, xquat,
        body_velocity, omega, body_mass, inertia, dt, *, fraction=0.5, edge_valid=True,
        node_valid=True, fixed=False, body_fixed=False) -> CableBodyStep:
    """Advance particles, nodes and bodies (E, count, 3) with positive scalar or (E,) dt.

    Use sph_cable_exchange's single sample per directed edge and supplied density.
    Integer body_id per node is -1 or a local body index at a chain end. Bound
    mass belongs to the body; anchor is a COM-relative vector in its local frame.
    Fixed bodies may supply prescribed speeds. No external or fluid internal forces.

    All loads are world vectors at entry: drag_force is nodal drag alone,
    node_force includes tension, reaction acts on constrained nodes and
    body_torque is about the initial COM. All three states are at exit.
    """
    dtype = pos.dtype
    if any(value.dtype != dtype or len(value) != len(pos) for value in (position, velocity, xpos)):
        raise ValueError('expected matching precision and environment count')
    nodes = position.shape[:2]
    owner = np.broadcast_to(body_id, nodes)
    if owner.dtype.kind not in 'iu' or np.any(owner < -1) or np.any(owner >= xpos.shape[1]):
        raise ValueError('expected body indices or -1')
    node_valid, fixed = (np.broadcast_to(value, nodes) for value in (node_valid, fixed))
    if node_valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean node masks')
    bound = node_valid & (owner >= 0)
    env, node = np.nonzero(bound)
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (S,2)')
    if np.any(edges < 0) or np.any(edges >= nodes[1]):
        raise ValueError('node index out of range')
    if np.any(np.bincount(edges.ravel().astype(np.intp), minlength=nodes[1])[node] != 1):
        raise ValueError('only cable ends can be bound')
    body = env, owner[env, node]
    local = np.broadcast_to(np.asarray(anchor, dtype=dtype), position.shape)[env, node]

    def bind(points, speeds, center, quat, linear, spin):
        arm = _math.rotate(local, quat[body])
        points[env, node] = center[body] + arm
        speeds[env, node] = linear[body] + np.cross(spin[body], arm)
        return arm

    points, speeds = position.copy(), velocity.copy()
    arm = bind(points, speeds, xpos, xquat, body_velocity, omega)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    mass, density = (np.broadcast_to(np.asarray(value, dtype=dtype), pos.shape[:2]) for value in (mass, density))
    inv_mass = np.asarray(inv_mass, dtype=dtype)
    constrained = fixed | bound | (inv_mass == 0)
    exchange = sph_cable_exchange(pos, vel, mass, density, valid, points, speeds, inv_mass, edges,
                                  smoothing_length, axial_drag, transverse_drag, 0, fraction=fraction,
                                  edge_valid=edge_valid, node_valid=node_valid, fixed=constrained)
    active = valid & np.isfinite(density) & (density > 0) & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    next_pos, next_vel, _ = sph_particle_step(pos, vel, mass, exchange.particle_force, 0, dt, active)
    cable = cable_axial_step.run(points, speeds, inv_mass, edges, rest_length, stiffness, damping,
                                 exchange.node_force, dt[:, None], edge_valid, node_valid, constrained)
    reaction = np.where((node_valid & constrained)[..., None], -cable.node_force, 0)
    load = cable.node_force[env, node]
    force, torque = np.zeros_like(xpos), np.zeros_like(xpos)
    np.add.at(force, body, load)
    np.add.at(torque, body, np.cross(arm, load))
    motion = maximal_free_motion.run(xpos, xquat, body_velocity, omega, body_mass, inertia,
                                     force, torque, 0, dt, body_fixed)
    bind(cable.position, cable.velocity, motion.xpos, motion.xquat, motion.velocity, motion.omega)
    return CableBodyStep(exchange.sample_pos, exchange.sample_vel, exchange.tangent, exchange.fluid_vel,
                         exchange.axial_force + exchange.transverse_force, exchange.particle_force,
                         exchange.node_force, cable.tension, cable.node_force, reaction, force, torque,
                         next_pos, next_vel, cable.position, cable.velocity, motion)
