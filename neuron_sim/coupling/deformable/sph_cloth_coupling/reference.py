"""Two-way SPH coupling to a deforming triangle mesh."""

import numpy as np

from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_cloth_coupling(
    pos, vel, mass, fluid_density, valid, node_pos, node_vel, node_mass, fixed,
    triangles, sample_face, barycentric, surface_density, smoothing_length,
    reference_density, pressure_coefficient, viscosity, dt,
):
    """Return entry samples, boundary loads and both semi-implicit exit states.

    Particle and node vectors have shapes (E,N,3) and (E,V,3). Supply the
    current fluid-only density (E,N). Shared triangles (F,3), sample_face (S,)
    and barycentric (S,3) specify material points. Each face splits its current
    area equally among its samples; surface_density (kg/m²) converts area to
    effective SPH mass, independent of inertial node_mass. Fixed nodes stay
    at their input positions and have zero velocity. dt is scalar or (E,).
    Only coupling forces are integrated. All real outputs use pos precision.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    environments, particles = pos.shape[:2]
    node_pos = np.asarray(node_pos, dtype=dtype)
    node_vel = np.asarray(node_vel, dtype=dtype)
    if node_pos.ndim != 3 or node_pos.shape[::2] != (environments, 3) or node_vel.shape != node_pos.shape:
        raise ValueError('expected matching node vectors (E,V,3)')
    triangles = np.asarray(triangles)
    sample_face = np.asarray(sample_face)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= node_pos.shape[1])):
        raise ValueError('expected valid triangle indices (F,3)')
    if (sample_face.ndim != 1 or sample_face.dtype.kind not in 'iu'
            or np.any(sample_face < 0) or np.any(sample_face >= len(triangles))):
        raise ValueError('expected valid sample face indices (S,)')
    samples = len(sample_face)
    weights = np.asarray(barycentric, dtype=dtype)
    if (weights.shape != (samples, 3) or not np.all(weights >= 0)
            or not np.all(np.abs(weights.sum(axis=1) - 1) <= 4 * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative barycentric triples summing to one')
    surface_density = np.asarray(surface_density, dtype=dtype)
    if surface_density.ndim or not np.isfinite(surface_density) or surface_density < 0:
        raise ValueError('expected finite nonnegative surface density')

    corners = node_pos[:, triangles]
    edges = corners[:, :, 1:] - corners[:, :, :1]
    area = np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=-1) / 2
    counts = np.bincount(sample_face.astype(np.intp), minlength=len(triangles))
    sample_area = area[:, sample_face] / counts[sample_face].astype(dtype)
    nodes = triangles[sample_face]
    sample_pos = np.sum(node_pos[:, nodes] * weights[..., None], axis=2)
    moving_vel = np.where(np.asarray(fixed)[..., None], 0, node_vel)
    sample_vel = np.sum(moving_vel[:, nodes] * weights[..., None], axis=2)

    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    active = valid & np.isfinite(mass) & (mass > 0)
    pairs = np.indices((particles, samples)).reshape(2, -1).T
    pairs = np.broadcast_to(pairs, (environments, *pairs.shape))
    sample_mass = sample_area * surface_density
    owners = np.broadcast_to(np.arange(samples), sample_mass.shape)
    increment, density, pressure, normal, drag, reaction, _ = sph_boundary(
        pos, vel, mass, fluid_density, active, sample_pos, sample_mass, sample_mass > 0,
        owners, sample_pos, sample_vel, np.zeros_like(sample_vel), pairs,
        np.ones(pairs.shape[:2], bool), smoothing_length, reference_density, pressure_coefficient, viscosity,
    )
    force = normal + drag
    next_pos, next_vel, bad_mass = sph_particle_step(pos, vel, mass, force, 0, dt, valid)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (environments,))
    cloth = cloth_node_step(
        nodes, reaction[:, :, None, :] * weights[..., None], np.empty((0, 4), int),
        np.empty((environments, 0, 4, 3), dtype), np.zeros_like(node_pos), node_mass,
        node_pos, node_vel, fixed, node_pos, step[:, None],
    )
    return dict(sample_pos=sample_pos, sample_vel=sample_vel, sample_area=sample_area,
                sample_reaction=reaction, density_increment=increment, density=density, pressure=pressure,
                pressure_force=normal, viscosity_force=drag, force=force, pos=next_pos, vel=next_vel,
                bad_mass=bad_mass, node_force=cloth.total_force, fixed_reaction=cloth.reaction,
                node_pos=cloth.position, node_vel=cloth.velocity)
