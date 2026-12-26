"""One masked Poly6 pressure step, with intermediate particle and pair fields."""

import numpy as np

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure


def sph_pressure_step(pos, vel, mass, neighbor_valid, smoothing_length, reference_density,
                      pressure_coefficient, external_force, dt, valid, *, eos):
    """Advance (E,N,3) states with (E,N) mass and participation flags.

    Either direction in the (E,N,N) candidate mask enables an undirected
    edge. Recheck support each call; use all True for exhaustive search.
    Positive finite participating masses contribute to density (including
    self once). Material fields broadcast to (E,N); external_force is in
    newtons, broadcastable to (E,N,3). dt is scalar or per environment.

    Return particle fields and lexicographic i<j slots: pair (E,P,2),
    pair_valid (E,P), grad_i (E,P,3) and pair_force (E,P,2,3).
    force is internal; total_force includes the applied force.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    nenv, nparticle = pos.shape[:2]
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    candidates = np.asarray(neighbor_valid, dtype=bool)
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('mass and valid must match the environment and particle axes')
    if candidates.shape != (nenv, nparticle, nparticle):
        raise ValueError('expected neighbor_valid (env, particle, particle)')
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('h must be a positive finite scalar')

    active = valid & np.isfinite(mass) & (mass > 0)
    coordinates = np.where(active[..., None], pos, 0)
    delta = coordinates[:, :, None] - coordinates[:, None, :]
    squared = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    neighbors = candidates | candidates.swapaxes(1, 2) | np.eye(nparticle, dtype=bool)
    neighbors &= active[:, :, None] & active[:, None, :] & (squared < radius2)
    scale = pos.dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    factor = np.where(neighbors, 1 - squared / radius2, 0)
    weight = scale * (factor * factor * factor)
    terms = np.sort(weight * np.where(active, mass, 0)[:, None, :], axis=-1)
    density = np.zeros_like(mass)
    for slot in range(nparticle):
        density += terms[..., slot]
    pressure = sph_pressure(density, np.asarray(reference_density, dtype=pos.dtype),
                            np.asarray(pressure_coefficient, dtype=pos.dtype), active, eos=eos)

    first, second = np.triu_indices(nparticle, 1)
    ids = np.stack((first, second), axis=-1).astype(np.int32)
    pair = np.broadcast_to(ids, (nenv, *ids.shape))
    pair_valid = neighbors[:, first, second]
    radial = factor[:, first, second]
    slope = (-6 * scale / radius2) * (radial * radial)
    grad_i = slope[..., None] * delta[:, first, second]
    pair_force = sph_pair_pressure_force(
        mass[:, ids].reshape(-1, 2), density[:, ids].reshape(-1, 2), pressure[:, ids].reshape(-1, 2),
        grad_i.reshape(-1, 3), active[:, ids].reshape(-1, 2), pair_valid.ravel(),
    ).reshape(*pair.shape, 3)
    force, count = sph_pair_force_gather(pair, pair_force[:, :, 0], pair_valid, nparticle)
    applied = np.broadcast_to(np.asarray(external_force, dtype=pos.dtype), pos.shape)
    total_force = force + np.where(active[..., None], applied, 0)
    new_pos, new_vel, bad_mass = sph_particle_step(pos, vel, mass, total_force, 0, dt, valid)
    return dict(neighbor_valid=neighbors, density=density, pressure=pressure, pair=pair,
                pair_valid=pair_valid, grad_i=grad_i, pair_force=pair_force, force=force,
                count=count, total_force=total_force, pos=new_pos, vel=new_vel, bad_mass=bad_mass)
