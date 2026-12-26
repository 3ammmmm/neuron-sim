"""One SPH surface exchange followed by compliant cloth-to-cable links."""

import numpy as np

from neuron_sim.coupling.deformable.cloth_cable_coupling.reference import cloth_cable_coupling
from neuron_sim.coupling.deformable.sph_cloth_coupling.reference import sph_cloth_coupling


def sph_cloth_cable_step(
    pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
    triangles, sample_face, barycentric, surface_density, smoothing_length,
    reference_density, pressure_coefficient, viscosity, dt, *, cable_pos, cable_vel,
    cable_mass, bindings, weights, coordinate, stiffness, damping, cable_fixed=False, active=True,
):
    """Advance only the two coupling interactions, in particle position precision.

    Inputs through dt follow sph_cloth_coupling (fluid-only density, scalar
    or per-environment dt). Each face splits its area among its samples once,
    independently of link count. There is no direct particle-cable interaction.
    Link inputs follow cloth_cable_coupling: (link, 5) triangle/segment indices,
    barycentric weights and segment coordinate. Springs use entry positions;
    dashpots use predicted cloth velocities. Fixed cloth velocities are zero,
    fixed cable velocities prescribed. Only the final velocities move positions.

    node_force and fixed_reaction include both stages. seam_impulse acts on
    the cloth at each link. momentum_change (E,3,3) records free impulses in
    fluid, cloth, cable order; their sum equals support_impulse (supports on
    system), excluding any prescribed velocity reset.
    """
    result = sph_cloth_coupling(
        pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
        triangles, sample_face, barycentric, surface_density, smoothing_length,
        reference_density, pressure_coefficient, viscosity, dt,
    )
    dtype = result['pos'].dtype
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))[:, None]
    predicted = result['node_vel']
    cloth, cable = cloth_cable_coupling(
        np.asarray(node_pos, dtype=dtype), predicted, np.asarray(cable_pos, dtype=dtype),
        np.asarray(cable_vel, dtype=dtype), bindings, weights, coordinate, stiffness, damping,
        node_mass, cable_mass, step, cloth_fixed=fixed, cable_fixed=cable_fixed, active=active,
    )
    face_force = result['node_force']
    total = face_force + cloth.node_force
    reaction = result['fixed_reaction'] + cloth.reaction
    impulses = step[..., None] * np.stack((
        result['force'].sum(axis=1), (total + reaction).sum(axis=1),
        (cable.node_force + cable.reaction).sum(axis=1),
    ), axis=1)
    result.update(
        face_force=face_force, predicted_vel=predicted, seam_force=cloth.node_force,
        seam_impulse=step[..., None] * cloth.point_force, cloth_point_vel=cloth.point_velocity,
        cable_point_vel=cable.point_velocity, node_force=total, fixed_reaction=reaction,
        node_pos=cloth.position, node_vel=cloth.velocity, cable_force=cable.node_force,
        cable_reaction=cable.reaction, cable_pos=cable.position, cable_vel=cable.velocity,
        momentum_change=impulses,
        support_impulse=step * (reaction.sum(axis=1) + cable.reaction.sum(axis=1)),
    )
    return result
