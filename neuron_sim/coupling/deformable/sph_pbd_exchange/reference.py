"""Explicit exchange between SPH particles and barycentric PBD samples."""

import numpy as np

from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def advance(pos, vel, mass, fluid_density, valid, position, velocity, inv_mass, node_valid,
            bindings, weights, boundary_mass, boundary_valid, pair, pair_valid, smoothing_length,
            reference_density, pressure_coefficient, viscosity, timestep, endpoints, rest_length,
            compliance, constraint_valid, iterations):
    """Advance both domains once without mutating inputs.

    Fluid (pos, vel) and node (position, velocity) vectors are (E,N,3) and
    (E,M,3). Shared (B,3) triangles with (E,B,3) weights define samples of
    effective mass (E,B). Pairs (E,P,2) index fluid and sample, in that order.
    Supply fluid-only density and cross pairs anew each frame. Exchange fields
    describe entry states; feed back the four updated vectors, not the samples.
    Distance edges (C,2) use (E,C) rest lengths, compliance and validity.
    """
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    if position.ndim != 3 or len(position) != len(pos) or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (E,M,3)')
    if inv_mass.shape != position.shape[:2] or node_valid.shape != inv_mass.shape or node_valid.dtype != np.bool_:
        raise ValueError('expected node inverse masses and boolean validity (E,M)')
    if any(field.dtype != pos.dtype for field in (position, velocity, inv_mass, weights)):
        raise TypeError('node fields and weights must match fluid precision')
    if not np.isfinite(inv_mass[node_valid]).all() or np.any(inv_mass[node_valid] < 0):
        raise ValueError('expected finite nonnegative inverse masses')
    if bindings.ndim != 2 or bindings.shape[1] != 3 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle bindings (B,3)')
    if np.any(bindings < 0) or np.any(bindings >= position.shape[1]):
        raise ValueError('binding index out of range')
    shape = (len(pos), len(bindings))
    if weights.shape != (*shape, 3) or boundary_valid.shape != shape or boundary_valid.dtype != np.bool_:
        raise ValueError('expected (E,B,3) weights and boolean (E,B) sample validity')
    active = boundary_valid & node_valid[:, bindings].all(axis=-1)
    if np.any(np.diff(np.sort(bindings[active.any(axis=0)]), axis=1) == 0):
        raise ValueError('active samples require three distinct nodes')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(np.abs(bary.sum(axis=1) - 1) > 3 * np.finfo(pos.dtype).eps)):
        raise ValueError('expected nonnegative barycentric weights summing to one')

    env, sample = np.nonzero(active)
    vertices = env[:, None], bindings[sample]
    boundary_pos = np.zeros_like(weights)
    boundary_vel = np.zeros_like(weights)
    boundary_pos[active] = (bary[..., None] * position[vertices]).sum(axis=1)
    moving_vel = np.where(inv_mass[vertices][..., None] > 0, velocity[vertices], 0)
    boundary_vel[active] = (bary[..., None] * moving_vel).sum(axis=1)

    mass = np.asarray(mass, dtype=pos.dtype)
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('expected fluid mass and validity (E,N)')
    fluid = valid & np.isfinite(mass) & (mass > 0)
    owners = np.broadcast_to(np.arange(len(bindings)), shape)
    increment, density, pressure, normal, drag, reaction, _ = sph_boundary(
        pos, vel, mass, fluid_density, fluid, boundary_pos, boundary_mass, active,
        owners, boundary_pos, boundary_vel, np.zeros_like(boundary_vel), pair, pair_valid,
        smoothing_length, reference_density, pressure_coefficient, viscosity)
    node_force = np.zeros_like(position)
    np.add.at(node_force, vertices, bary[..., None] * reaction[active, None, :])
    acceleration = node_force * np.where(node_valid, inv_mass, 0)[..., None]
    nodes = pbd_compliant_step(timestep, position, velocity, acceleration, inv_mass, rest_length,
                               compliance, endpoints, node_valid, constraint_valid, iterations, substeps=1)
    new_pos, new_vel, bad_mass = sph_particle_step(pos, vel, mass, normal + drag, 0, timestep, valid)
    return dict(boundary_pos=boundary_pos, boundary_vel=boundary_vel, increment=increment, density=density,
                pressure=pressure, pressure_force=normal, viscous_force=drag, reaction=reaction,
                node_force=node_force, pos=new_pos, vel=new_vel, bad_mass=bad_mass, **nodes._asdict())
