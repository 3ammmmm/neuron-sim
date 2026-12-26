"""One-link probes for a shared COM, with a separate, single rigid commit."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.coupling.mpm_rigid.mpm_rigid_coupling import reference as mpm_rigid_coupling
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling
from neuron_sim.coupling.fem_rigid.fem_rigid_attachment.reference import fem_rigid_attachment
from neuron_sim.constraint.maximal.maximal_free_motion.reference import run as commit
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.reference import pbd_rigid_attachment
from neuron_sim.coupling.sph_rigid.sph_rigid_coupling.reference import sph_rigid_coupling


@dataclass(frozen=True)
class Body:
    """One body per environment; explicit (E,1) mass and fixed mask, body-frame inertia."""

    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    mass: np.ndarray
    inertia: np.ndarray
    fixed: np.ndarray


@dataclass(frozen=True)
class Source:
    """Unit-mass nodes (E,N,3), one local xyz offset and (E,1) link mask."""

    family: str
    local: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    active: np.ndarray


@dataclass(frozen=True)
class Exchange:
    point: np.ndarray
    impulse: np.ndarray
    angular_impulse: np.ndarray
    source: Source


@dataclass(frozen=True)
class Frame:
    exchanges: dict[str, Exchange]
    impulse: np.ndarray
    angular_impulse: np.ndarray
    support_impulse: np.ndarray
    support_angular_impulse: np.ndarray
    body: Body


def probe(body, source, dt):
    """Discard private rigid predictions. Return the load about the entry COM and free nodes."""
    position, velocity, active = source.position, source.velocity, source.active
    dtype = body.xpos.dtype
    count = len(position)
    local = np.broadcast_to(source.local, body.xpos.shape)
    arm = _math.rotate(local, body.xquat)
    point = body.xpos + arm
    states = body.xpos, body.xquat, body.velocity, body.omega, body.mass, body.inertia
    zero = np.zeros_like(body.xpos)
    unit = np.ones((count, 1), dtype)
    valid = np.ones((count, 1), bool)
    owner = np.zeros((count, 1), int)

    if source.family == 'cloth':
        result = cloth_rigid_coupling(
            position, velocity, 1, *states, [[0, 1, 2, 0]], [.5, .25, .25], local, 2, 0, dt,
            active=active, body_fixed=body.fixed,
        )
        impulse = result.attachment.anchor_force * dt
        nodes = result.cloth
    elif source.family == 'fem':
        reference = np.vstack((np.zeros((1, 3), dtype), np.eye(3, dtype=dtype)))
        result = fem_rigid_attachment(
            reference, np.array([[0, 1, 2, 3]]), np.full((1, 3), .25, dtype), np.array([[0]]),
            np.array([0]), source.local.reshape(1, 3), 2, 0, position, velocity,
            np.zeros((count, 1, 4, 3), dtype), True, np.zeros_like(position), 1, False,
            *states, zero, zero, body.fixed, dt, active,
        )
        impulse = dt * result.body_force
        nodes = result.nodal
    elif source.family == 'cable':
        result = cable_rigid_coupling.run(
            position, velocity, 1, np.array([[0, 1]]), .5, 2, 0, position, 0, 0,
            np.column_stack((np.where(active[:, 0], 0, -1), -np.ones(count, int))), local,
            *states, zero, zero, 0, dt, edge_valid=active, body_fixed=body.fixed,
        )
        impulse = dt * result.body_force
        nodes = result.cable
    elif source.family == 'sph':
        result = sph_rigid_coupling(
            position, velocity, unit, unit, valid, local, unit, valid, owner, *states,
            np.zeros((count, 1, 2), int), active, 1, 1, 1, 0, dt, fixed=body.fixed,
        )
        impulse = dt * result['body_force']
        position, velocity = result['pos'], result['vel']
    elif source.family == 'mpm':
        result = mpm_rigid_coupling.run(
            position, unit, velocity, valid, [0, 0, 0], 1, (3, 3, 3), dt,
            xpos=body.xpos, xquat=body.xquat, body_velocity=body.velocity, omega=body.omega,
            body_mass=body.mass, inertia=body.inertia, node_index=[13], body_id=owner,
            point=point, normal=[1, 0, 0], enabled=active, fixed=body.fixed,
        )
        impulse = result.body_impulse
        position, velocity = result.particle_position, result.particle_velocity
    elif source.family == 'pbd':
        mobile = ~body.fixed
        inverse = np.zeros_like(body.inertia)
        inverse[mobile] = np.linalg.inv(body.inertia[mobile])
        nodes = pbd_rigid_attachment(
            dt, position, position + dt * velocity, unit, valid, body.xpos, body.xquat,
            body.xpos, body.xquat, mobile / body.mass, inverse, valid, np.array([[0]]),
            unit[..., None], np.array([0]), local, unit * dt**2, active, 1,
        )
        impulse = -nodes.multiplier / dt
    else:
        raise ValueError(source.family)

    if source.family not in ('sph', 'mpm'):
        position, velocity = nodes.position, nodes.velocity
    updated = replace(source, position=position, velocity=velocity)
    return Exchange(point, impulse, np.cross(arm, impulse), updated)


def shared_rigid_exchange(body, sources, dt):
    """Probe a named mapping in insertion order; sum world impulses before one step.

    Positive scalar dt. PBD uses one projection at the entry rigid pose, not a
    second drift. MPM uses the central node of a unit 3³ grid, normal +x.
    Cable node zero belongs to the body while attached, not to the free mass.
    """
    exchanges = {name: probe(body, source, dt) for name, source in sources.items()}
    linear = np.zeros_like(body.xpos)
    angular = np.zeros_like(body.xpos)
    for exchange in exchanges.values():
        linear += exchange.impulse
        angular += exchange.angular_impulse
    motion = commit(body.xpos, body.xquat, body.velocity, body.omega, body.mass, body.inertia,
                    linear / dt, angular / dt, 0, dt, fixed=body.fixed)
    updated = replace(body, xpos=motion.xpos, xquat=motion.xquat, velocity=motion.velocity, omega=motion.omega)
    for exchange in exchanges.values():
        source = exchange.source
        if source.family == 'cable':
            arm = _math.rotate(source.local, updated.xquat)
            active = source.active[:, 0]
            source.position[active, :1] = (updated.xpos + arm)[active]
            source.velocity[active, :1] = (updated.velocity + np.cross(updated.omega, arm))[active]
    fixed = body.fixed[..., None]
    return Frame(exchanges, linear, angular, np.where(fixed, -linear, 0), np.where(fixed, -angular, 0), updated)
