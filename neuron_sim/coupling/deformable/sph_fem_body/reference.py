"""One explicit SPH, tetrahedral solid and rigid support step."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface
from neuron_sim.coupling.deformable.sph_fem_coupling.reference import sph_fem_coupling


def sph_fem_body(
    pos, vel, mass, valid, reference, tets, position, velocity, inv_mass, fixed,
    faces, weights, boundary_mass, smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
    *, points, candidates, body_id, local_anchor, stiffness, damping, xpos, xquat, body_velocity, omega,
    body_mass, inertia, body_fixed=False, active=True, external_force=0, node_force=0, element_force=None,
    element_valid=True, force=0, torque=0,
):
    """Extend sph_fem_coupling with compliant links evaluated at the same entry state.

    faces and weights are ordered surface triples. Independent reference points
    (L,3) bind to candidate tets; body_id (L,) selects a COM-local anchor per
    link. active, stiffness and damping broadcast to (env,L). World velocities
    and wxyz body-to-world orientations follow maximal_free_motion.run.

    Only pos/vel, position/velocity and xpos/xquat/body_velocity/omega are exit
    fields. feedback is fluid-only; embedded.external_force is link-only.
    body_force and body_torque are link loads about the COM, excluding user
    force and torque. Fixed reactions balance total loads and are not applied
    again. Supply any gravity via the external loads.
    """
    dtype = position.dtype
    shape = (len(position), len(points))
    if body_id.shape != (len(points),) or body_id.dtype.kind not in 'iu' or local_anchor.shape != points.shape:
        raise ValueError('expected integer body_id (link,) and local_anchor (link, 3)')
    if xpos.ndim != 3 or len(xpos) != len(position) or xpos.dtype != dtype or local_anchor.dtype != dtype:
        raise ValueError('expected matching body environments and precision')
    if np.any(body_id < 0) or np.any(body_id >= xpos.shape[1]):
        raise IndexError('support body index out of range')
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')

    def coefficient(value):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative stiffness and damping')
        return field[..., None]

    embedded = fem_embedded_surface(reference, tets, points, candidates, position, velocity,
                                    np.zeros((*shape, 3), dtype=dtype))
    arm = _math.rotate(local_anchor, xquat[:, body_id])
    anchor_position = xpos[:, body_id] + arm
    anchor_velocity = body_velocity[:, body_id] + np.cross(omega[:, body_id], arm)
    enabled = active & embedded.valid
    spring = coefficient(stiffness) * (anchor_position - embedded.position)
    damper = coefficient(damping) * (anchor_velocity - embedded.velocity)
    point_force = np.where(enabled[..., None], spring + damper, 0)
    env, link = np.nonzero(enabled)
    nodes = tets[embedded.owner[link]]
    load = point_force[env, link]
    np.add.at(embedded.external_force, (env[:, None], nodes), embedded.weights[link, :, None] * load[:, None])
    body_force = np.zeros_like(xpos)
    body_torque = np.zeros_like(xpos)
    targets = env, body_id[link]
    np.add.at(body_force, targets, -load)
    np.add.at(body_torque, targets, np.cross(arm[env, link], -load))

    result = sph_fem_coupling(
        pos, vel, mass, valid, reference, tets, position, velocity, inv_mass, fixed, faces, weights,
        boundary_mass, smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
        external_force=external_force, node_force=np.asarray(node_force, dtype=dtype) + embedded.external_force,
        element_force=element_force, element_valid=element_valid,
    )
    total_force = body_force + np.asarray(force, dtype=dtype)
    total_torque = body_torque + np.asarray(torque, dtype=dtype)
    rigid = maximal_free_motion.run(xpos, xquat, body_velocity, omega, body_mass, inertia,
                                    total_force, total_torque, 0, dt, fixed=body_fixed)
    supported = (rigid.inv_mass == 0)[..., None]
    result.update(
        embedded=embedded, anchor_position=anchor_position, anchor_velocity=anchor_velocity,
        point_force=point_force, body_force=body_force, body_torque=body_torque,
        node_reaction=np.where(np.asarray(fixed)[..., None], -result['total_node_force'], 0),
        body_reaction=np.where(supported, -total_force, 0), torque_reaction=np.where(supported, -total_torque, 0),
        xpos=rigid.xpos, xquat=rigid.xquat, body_velocity=rigid.velocity, omega=rigid.omega,
    )
    return result
