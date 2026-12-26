"""Well-balanced SPH pressure and gravity step."""

import numpy as np

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_hydrostatic_balance(pos, vel, mass, valid, density, pressure, reference_density,
                            gravity, free_surface, smoothing_length, dt):
    """Advance (E,N,3) states from supplied (E,N) density and total gauge pressure.

    gravity and a point on the zero-pressure plane are (3,) or (E,3).
    The signed reference field rho0 g dot (x - free_surface) extends across
    that plane; valid selects fluid particles. rho0 and dt are scalar or (E,).
    Use its analytic gradient even for isolated particles, and symmetric
    Poly6 forces only for the residual pressure. Rebuild all pairs at r < h.
    Inactive particles keep their states and have zero stage fields.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    nenv, size = pos.shape[:2]
    vel = np.asarray(vel, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    pressure = np.asarray(pressure, dtype=dtype)
    if vel.shape != pos.shape or not mass.shape == density.shape == pressure.shape == valid.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    if np.shape(gravity) not in ((3,), (nenv, 3)) or np.shape(free_surface) not in ((3,), (nenv, 3)):
        raise ValueError('expected gravity and free_surface (3,) or (env, 3)')
    gravity = np.broadcast_to(np.asarray(gravity, dtype=dtype), (nenv, 3))
    surface = np.broadcast_to(np.asarray(free_surface, dtype=dtype), (nenv, 3))
    rho0 = np.broadcast_to(np.asarray(reference_density, dtype=dtype), (nenv,))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected finite nonnegative dt')
    if not (np.all(np.isfinite(rho0) & (rho0 > 0)) and np.isfinite(gravity).all() and np.isfinite(surface).all()):
        raise ValueError('expected positive finite reference density and finite gravity and surface')

    bad_mass = valid & (~np.isfinite(mass) | (mass <= 0))
    active = valid & ~bad_mass & np.isfinite(density) & (density > 0) & np.isfinite(pressure)
    active &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    rows = np.nonzero(active)
    env = rows[0]
    background = np.zeros_like(pressure)
    background[rows] = rho0[env] * np.sum((pos[rows] - surface[env]) * gravity[env], axis=-1)
    perturbation = np.subtract(pressure, background, where=active, out=np.zeros_like(pressure))
    buoyancy = np.zeros_like(pos)
    buoyancy[rows] = ((density[rows] - rho0[env]) / density[rows])[:, None] * gravity[env]

    radius = np.asarray(smoothing_length, dtype=dtype)
    grid = sph_cell_neighbors(pos, active, np.zeros(3, dtype), radius, radius, size * (size - 1) // 2)
    batch, slot = np.nonzero(grid.pair_valid)
    ends = grid.pair[batch, slot]
    index = batch[:, None], ends
    delta = pos[batch, ends[:, 0]] - pos[batch, ends[:, 1]]
    radius2 = radius * radius
    radial = 1 - np.sum(delta * delta, axis=-1) / radius2
    slope = dtype.type(-945 / (32 * np.pi)) / (radius2 * radius2 * radius)
    gradient = (slope * radial**2)[:, None] * delta
    pair_force = np.zeros((*grid.pair.shape, 3), dtype=dtype)
    pair_force[batch, slot] = sph_pair_pressure_force(
        mass[index], density[index], perturbation[index], gradient, active[index], grid.pair_valid[batch, slot])
    force, degree = sph_pair_force_gather(grid.pair, pair_force[:, :, 0], grid.pair_valid, size)
    acceleration = buoyancy.copy()
    acceleration[rows] += force[rows] / mass[rows][:, None]
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, np.zeros_like(pos), acceleration, dt, active)
    return dict(background_pressure=background, perturbation_pressure=perturbation, buoyancy_acc=buoyancy,
                pair=grid.pair, pair_valid=grid.pair_valid, pair_force=pair_force, degree=degree,
                perturbation_force=force, acceleration=acceleration, pos=new_pos, vel=new_vel,
                active=active, bad_mass=bad_mass)
