"""Moving tetrahedral boundaries for a coupled SPH step."""

import numpy as np

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity


def _samples(reference, tets, position, velocity, faces, weights):
    mesh = fem_boundary_mesh(reference, tets, position)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer sample faces (sample, 3)')
    if np.any(faces < 0) or np.any(faces >= len(reference)):
        raise IndexError('sample node out of bounds')
    if (weights.shape != faces.shape or not np.isfinite(weights).all() or np.any(weights < 0)
            or np.any(abs(weights.sum(axis=1) - 1) > 8 * np.finfo(position.dtype).eps)):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    lookup = {tuple(key): slot for slot, key in enumerate(np.sort(mesh.faces, axis=1))}
    valid = np.zeros((len(position), len(faces)), dtype=bool)
    for sample, key in enumerate(np.sort(faces, axis=1)):
        slot = lookup.get(tuple(key))
        if slot is not None:
            valid[:, sample] = ~mesh.degenerate_faces[:, slot]

    def interpolate(field):
        value = (field[:, faces] * weights[..., None]).sum(axis=2)
        return np.where(valid[..., None], value, 0)

    return valid, interpolate(position), interpolate(velocity)


def sph_fem_coupling(pos, vel, mass, valid, reference, tets, position, velocity, inv_mass, fixed,
                     faces, weights, boundary_mass, smoothing_length, reference_density,
                     pressure_coefficient, viscosity, dt, *, external_force=0, node_force=0,
                     element_force=None, element_valid=True):
    """Advance particles (E,N,3) and volume nodes (E,V,3) from one common snapshot.

    Each (B,3) faces row gives global node IDs in the order of its material
    barycentric weights. Multiple samples may share a face. Only singleton
    noncollapsed faces contribute. Effective masses broadcast to (E,B).
    reference (V,3) and tets (T,4) are shared. dt is scalar or (E,).
    Optional forces act on particles, nodes, or tet corners (E,T,4,3).
    Only pos, vel, position and velocity are exit fields. Fixed nodes keep
    their loads in total_node_force, excluding the support reaction.
    """
    dtype = pos.dtype
    if position.dtype != dtype or len(position) != len(pos) or velocity.shape != position.shape:
        raise ValueError('expected matching fluid and solid environments and precision')
    weights = np.asarray(weights, dtype=dtype)
    faces = np.asarray(faces)
    enabled, point, speed = _samples(reference, tets, position, velocity, faces, weights)
    sample_mass = np.broadcast_to(np.asarray(boundary_mass, dtype=dtype), enabled.shape)
    if np.any(enabled & (~np.isfinite(sample_mass) | (sample_mass < 0))):
        raise ValueError('expected finite nonnegative boundary mass')

    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    active = valid & (mass > 0) & np.isfinite(mass)
    nenv, count = pos.shape[:2]
    radius = np.asarray(smoothing_length, dtype=dtype)
    grid = sph_cell_neighbors(pos, active, np.zeros(3), radius, radius, count * (count - 1) // 2)
    env, slot = np.nonzero(grid.pair_valid)
    endpoints = grid.pair[env, slot]
    base, gradient = _poly6(pos, mass, active, radius, env, endpoints)

    sample_id = np.broadcast_to(np.arange(len(faces)), enabled.shape)
    pairs = np.indices((count, len(faces))).reshape(2, -1).T
    pairs = np.broadcast_to(pairs, (nenv, *pairs.shape))
    pair_valid = (active[:, :, None] & enabled[:, None, :]).reshape(pairs.shape[:2])
    increment, density, pressure, normal, drag, reaction, _ = sph_boundary(
        pos, vel, mass, base, active, point, sample_mass, enabled, sample_id, point, speed,
        np.zeros_like(speed), pairs, pair_valid, radius, reference_density, pressure_coefficient, viscosity)

    index = env[:, None], endpoints
    pair_force = sph_pair_pressure_force(mass[index], density[index], pressure[index], gradient,
                                         active[index], grid.pair_valid[env, slot])
    _, _, viscous = sph_viscosity(pos, vel, mass, density, radius, viscosity, active, grid.pair, grid.pair_valid)
    force = normal + drag + viscous + np.where(active[..., None], np.asarray(external_force, dtype=dtype), 0)
    np.add.at(force, index, pair_force)
    next_pos, next_vel, bad_mass = sph_particle_step(pos, vel, mass, force, 0, dt, valid)

    feedback = np.zeros_like(position)
    np.add.at(feedback, (np.arange(nenv)[:, None, None], faces), reaction[:, :, None] * weights[..., None])
    applied = feedback + np.asarray(node_force, dtype=dtype)
    if element_force is None:
        element_force = np.zeros((nenv, len(tets), 4, 3), dtype=dtype)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    solid = fem_nodal_step(tets, element_force, element_valid, applied, inv_mass, fixed,
                           position, velocity, step[:, None])
    return dict(boundary_valid=enabled, boundary_pos=point, boundary_vel=speed, boundary_density=increment,
                density=density, pressure=pressure, boundary_pressure_force=normal, boundary_viscosity_force=drag,
                reaction=reaction, feedback=feedback, total_force=force, total_node_force=solid.total_force,
                bad_mass=bad_mass, pos=next_pos, vel=next_vel, position=solid.position, velocity=solid.velocity)
