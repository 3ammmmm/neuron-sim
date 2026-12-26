"""Compliant attachments between tetrahedral material points and rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.fem.core.fem_embedded_surface.reference import FemEmbeddedSurface, fem_embedded_surface
from neuron_sim.fem.core.fem_nodal_step.reference import FemNodalStep, fem_nodal_step


class FemRigidAttachment(NamedTuple):
    embedded: FemEmbeddedSurface
    anchor_position: np.ndarray
    anchor_velocity: np.ndarray
    point_force: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray
    nodal: FemNodalStep
    rigid: maximal_free_motion.FreeMotionResult
    node_reaction: np.ndarray
    body_reaction: np.ndarray
    torque_reaction: np.ndarray


def fem_rigid_attachment(
    reference, tets, points, candidates, body_id, local_anchor, stiffness, damping,
    position, velocity, element_force, valid, external_force, inv_mass, fixed,
    xpos, xquat, body_velocity, omega, mass, inertia, force, torque, body_fixed, dt, active=True,
) -> FemRigidAttachment:
    """Advance both systems once from the same input frame (world vectors, wxyz poses).

    Each reference point has a body_id and a local_anchor relative to its COM.
    Coefficients and active broadcast to (env, point); use (env, 1) per scene.
    Unbound or disabled links transmit nothing but retain endpoint diagnostics.
    valid masks element forces only. Supply all external loads including gravity.
    dt broadcasts to (env,). embedded.external_force and body_force/body_torque
    are link loads only; support reactions balance total applied loads at nodes
    and body COMs. Vector damping can produce a couple across separated ends.
    """
    dtype = position.dtype
    shape = (len(position), len(points))
    embedded = fem_embedded_surface(reference, tets, points, candidates, position, velocity,
                                    np.zeros((*shape, 3), dtype=dtype))
    if body_id.shape != (len(points),) or body_id.dtype.kind not in 'iu' or local_anchor.shape != points.shape:
        raise ValueError('expected integer body_id (point,) and local_anchor (point, 3)')
    if xpos.ndim != 3 or len(xpos) != len(position) or external_force.shape != position.shape:
        raise ValueError('expected matching environments and external load shapes')
    if force.shape != xpos.shape or torque.shape != xpos.shape:
        raise ValueError('expected body loads matching xpos')
    if np.any(body_id < 0) or np.any(body_id >= xpos.shape[1]):
        raise IndexError('attachment body index out of range')
    if any(field.dtype != dtype for field in (local_anchor, xpos, external_force, force, torque)):
        raise TypeError('expected matching FEM and rigid body dtypes')
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    enabled = active & embedded.valid

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative stiffness and damping')
        return field[..., None]

    arm = _math.rotate(local_anchor[None], xquat[:, body_id])
    anchor_position = xpos[:, body_id] + arm
    anchor_velocity = body_velocity[:, body_id] + np.cross(omega[:, body_id], arm)
    spring = coefficient(stiffness) * (anchor_position - embedded.position)
    dashpot = coefficient(damping) * (anchor_velocity - embedded.velocity)
    point_force = np.where(enabled[..., None], spring + dashpot, 0)
    env, link = np.nonzero(enabled)
    nodes = tets[embedded.owner[link]]
    load = point_force[env, link]
    np.add.at(embedded.external_force, (env[:, None], nodes), embedded.weights[link, :, None] * load[:, None])
    body_force = np.zeros_like(xpos)
    body_torque = np.zeros_like(xpos)
    targets = (env, body_id[link])
    np.add.at(body_force, targets, -load)
    np.add.at(body_torque, targets, np.cross(arm[env, link], -load))

    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))
    nodal = fem_nodal_step(tets, element_force, valid, external_force + embedded.external_force,
                           inv_mass, fixed, position, velocity, step[:, None])
    total_force = force + body_force
    total_torque = torque + body_torque
    rigid = maximal_free_motion.run(xpos, xquat, body_velocity, omega, mass, inertia, total_force, total_torque,
                                    0, step, fixed=body_fixed)
    supported = (rigid.inv_mass == 0)[..., None]
    return FemRigidAttachment(
        embedded, anchor_position, anchor_velocity, point_force, body_force, body_torque, nodal, rigid,
        np.where(np.asarray(fixed)[..., None], -nodal.total_force, 0),
        np.where(supported, -total_force, 0), np.where(supported, -total_torque, 0),
    )
