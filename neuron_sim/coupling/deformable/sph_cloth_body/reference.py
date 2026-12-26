"""One simultaneous SPH, triangle cloth and rigid attachment exchange."""

import numpy as np

from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_cloth_body(
    pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
    triangles, sample_face, barycentric, surface_density, smoothing_length,
    reference_density, pressure_coefficient, viscosity, xpos, xquat, body_velocity,
    omega, body_mass, inertia, bindings, weights, local_offset, stiffness, damping,
    dt, *, active=True, body_fixed=False,
):
    """Advance one substep from a common snapshot, with coupling forces only.

    Particle, node and COM vectors are (env, count, 3). Supply fluid-only
    density and scalar or per-environment dt. Shared triangles (F,3) use
    sample_face (S,) and barycentric (S,3); samples split current face area
    equally. Bindings (A,4) list three nodes and a body; weights and local
    COM offsets broadcast to (env,A,3). Unit wxyz rotates body to world.
    Fixed nodes are stationary; fixed bodies retain their supplied speeds.
    Loads and sample fields refer to entry, state fields to exit.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 particle vectors')
    environments, particles = pos.shape[:2]
    node_pos = np.asarray(node_pos, dtype=dtype)
    node_vel = np.asarray(node_vel, dtype=dtype)
    if node_pos.ndim != 3 or node_pos.shape[::2] != (environments, 3) or node_vel.shape != node_pos.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    node_vel = np.where(np.asarray(fixed)[..., None], 0, node_vel)
    triangles = np.asarray(triangles)
    faces = np.asarray(sample_face)
    bary = np.asarray(barycentric, dtype=dtype)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= node_pos.shape[1])):
        raise ValueError('invalid triangle topology')
    if (faces.ndim != 1 or faces.dtype.kind not in 'iu'
            or np.any(faces < 0) or np.any(faces >= len(triangles))):
        raise ValueError('invalid sample face')
    if (bary.shape != (len(faces), 3) or not np.all(bary >= 0)
            or not np.all(abs(bary.sum(axis=1) - 1) <= 4 * np.finfo(dtype).eps)):
        raise ValueError('invalid sample weights')
    surface_density = np.asarray(surface_density, dtype=dtype)
    if surface_density.ndim or not np.isfinite(surface_density) or surface_density < 0:
        raise ValueError('expected finite nonnegative surface density')

    first, second, third = triangles.T
    edges = np.cross(node_pos[:, second] - node_pos[:, first], node_pos[:, third] - node_pos[:, first])
    area = np.linalg.norm(edges, axis=-1) * .5
    count = np.bincount(faces.astype(np.intp), minlength=len(triangles))
    sample_area = area[:, faces] / count[faces].astype(dtype)
    sample_mass = surface_density * sample_area
    corners = triangles[faces]
    sample_pos = (node_pos[:, corners] * bary[..., None]).sum(axis=2)
    sample_vel = (node_vel[:, corners] * bary[..., None]).sum(axis=2)

    mass = np.asarray(mass, dtype=dtype)
    enabled = np.asarray(valid, dtype=bool) & (mass > 0) & np.isfinite(mass)
    samples = np.arange(len(faces))
    pairs = np.stack((np.repeat(np.arange(particles), len(faces)), np.tile(samples, particles)), axis=-1)
    pairs = np.broadcast_to(pairs, (environments, *pairs.shape))
    increment, density, pressure, normal, drag, reaction, _ = sph_boundary(
        pos, vel, mass, fluid_density, enabled, sample_pos, sample_mass, sample_mass > 0,
        np.broadcast_to(samples, sample_mass.shape), sample_pos, sample_vel, np.zeros_like(sample_vel),
        pairs, np.ones(pairs.shape[:2], bool), smoothing_length, reference_density, pressure_coefficient, viscosity,
    )
    face_force = np.zeros((*area.shape, 3), dtype)
    fluid_node_force = np.zeros_like(node_pos)
    np.add.at(face_force, (slice(None), faces), reaction)
    np.add.at(fluid_node_force, (slice(None), corners), reaction[:, :, None, :] * bary[..., None])

    coupled = cloth_rigid_coupling(
        node_pos, node_vel, node_mass, xpos, xquat, body_velocity, omega, body_mass, inertia,
        bindings, weights, local_offset, stiffness, damping, dt, active=active,
        fixed=fixed, body_fixed=body_fixed, external_force=fluid_node_force,
    )
    force = normal + drag
    next_pos, next_vel, bad_mass = sph_particle_step(pos, vel, mass, force, 0, dt, valid)
    loads, cloth, rigid = coupled.attachment, coupled.cloth, coupled.rigid
    return dict(
        sample_pos=sample_pos, sample_vel=sample_vel, sample_area=sample_area, sample_reaction=reaction,
        density_increment=increment, density=density, pressure=pressure, pressure_force=normal,
        viscosity_force=drag, force=force, pos=next_pos, vel=next_vel, bad_mass=bad_mass,
        face_force=face_force, fluid_node_force=fluid_node_force, attachment_node_force=loads.node_force,
        node_force=cloth.total_force, fixed_reaction=cloth.reaction, node_pos=cloth.position, node_vel=cloth.velocity,
        target_position=coupled.target_position, target_velocity=coupled.target_velocity,
        point_force=loads.point_force, body_force=loads.anchor_force, body_torque=loads.anchor_torque,
        xpos=rigid.xpos, xquat=rigid.xquat, body_velocity=rigid.velocity, omega=rigid.omega,
    )
