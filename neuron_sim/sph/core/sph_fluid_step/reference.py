"""One SPH step with a fresh, capacity-limited cell search."""

import numpy as np

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity


def _poly6(pos, mass, active, radius, env, endpoints):
    """Return particle densities and first-end gradients for retained pairs only."""
    left, right = endpoints.T
    delta = pos[env, left] - pos[env, right]
    radius2 = radius * radius
    scale = pos.dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    base = 1 - np.sum(delta * delta, axis=-1) / radius2
    weight = scale * (base * base * base)
    gradient = ((-6 * scale / radius2) * (base * base))[:, None] * delta

    self_env, particle = np.nonzero(active)
    rows = np.concatenate((self_env, env, env))
    ids = np.concatenate((particle, left, right))
    terms = np.concatenate((scale * mass[active], weight * mass[env, right], weight * mass[env, left]))
    order = np.argsort(terms)
    density = np.zeros_like(mass)
    np.add.at(density, (rows[order], ids[order]), terms[order])
    return density, gradient


def sph_fluid_step(pos, vel, mass, valid, origin, cell_size, smoothing_length, capacity,
                   reference_density, pressure_coefficient, viscosity, external_force, dt, *, eos):
    """Advance (E,N,3) states once, returning a dict of entry fields and exit pos/vel.

    Rebuild cells for valid (E,N) particles with positive finite mass. count is
    the full pair count per environment; on overflow only the lexicographic
    prefix marked by pair_valid contributes to density and both forces. Each
    active particle also contributes its own kernel value once. force is the
    internal sum; total_force includes external_force (N), broadcast to pos.
    dt is scalar or (E,); eos='linear' uses material fields broadcast to mass.
    """
    pos = np.asarray(pos)
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('expected mass and valid (env, particle)')
    active = valid & np.isfinite(mass) & (mass > 0)
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    grid = sph_cell_neighbors(pos, active, origin, cell_size, radius, capacity)
    env, slot = np.nonzero(grid.pair_valid)
    endpoints = grid.pair[env, slot]
    density, gradient = _poly6(pos, mass, active, radius, env, endpoints)
    pressure = sph_pressure(density, np.asarray(reference_density, dtype=pos.dtype),
                            np.asarray(pressure_coefficient, dtype=pos.dtype), active, eos=eos)

    index = (env[:, None], endpoints)
    pressure_pair = np.zeros((*grid.pair.shape, 3), dtype=pos.dtype)
    pressure_pair[env, slot] = sph_pair_pressure_force(
        mass[index], density[index], pressure[index], gradient, active[index], grid.pair_valid[env, slot])
    pressure_force, degree = sph_pair_force_gather(grid.pair, pressure_pair[:, :, 0], grid.pair_valid, pos.shape[1])
    weight, viscous_pair, viscous_force = sph_viscosity(
        pos, vel, mass, density, radius, viscosity, active, grid.pair, grid.pair_valid)
    force = pressure_force + viscous_force
    applied = np.broadcast_to(np.asarray(external_force, dtype=pos.dtype), pos.shape)
    total_force = force + np.where(active[..., None], applied, 0)
    new_pos, new_vel, bad_mass = sph_particle_step(pos, vel, mass, total_force, 0, dt, valid)
    return dict(**grid._asdict(), density=density, pressure=pressure, degree=degree,
                pressure_pair=pressure_pair, pressure_force=pressure_force, viscosity_weight=weight,
                viscous_pair=viscous_pair, viscous_force=viscous_force, force=force, total_force=total_force,
                pos=new_pos, vel=new_vel, bad_mass=bad_mass)
