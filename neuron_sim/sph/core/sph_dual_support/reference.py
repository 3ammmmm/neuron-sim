"""Conservative three-dimensional Poly6 step with local smoothing lengths."""

import numpy as np

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure


def sph_dual_support(pos, vel, mass, smoothing_length, reference_density, pressure_coefficient,
                     external_force, dt, valid, *, eos):
    """Rebuild support and advance (E,N,3) states by one semi-implicit step.

    Mass and valid are (E,N); lengths and material fields broadcast to (E,N).
    external_force broadcasts to pos; dt is scalar or (E,). Lengths are fixed
    within a step but may change between calls. Directed neighbor_valid and
    weight (E,N,N) include self. grad[env,i,j] differentiates W_ij(h_i)
    with respect to x_i. Each lexicographic i<j slot in pair (E,P,2) is
    enabled by either support; pair_force (E,P,2,3) follows endpoint order.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    nenv, size = pos.shape[:2]
    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if mass.shape != (nenv, size) or valid.shape != mass.shape:
        raise ValueError('mass and valid must match the environment and particle axes')
    active = valid & np.isfinite(mass) & (mass > 0)
    radius = np.where(active, np.broadcast_to(np.asarray(smoothing_length, dtype=dtype), mass.shape), 1)
    if not np.all(np.isfinite(radius) & (radius > 0)) or not np.isfinite(pos[active]).all():
        raise ValueError('active positions must be finite and lengths finite and positive')

    coordinates = np.where(active[..., None], pos, 0)
    delta = coordinates[:, :, None] - coordinates[:, None, :]
    distance2 = np.sum(delta * delta, axis=-1)
    square = radius * radius
    neighbor = active[:, :, None] & active[:, None, :] & (distance2 < square[..., None])
    factor = np.where(neighbor, 1 - distance2 / square[..., None], 0)
    scale = dtype.type(315 / (64 * np.pi)) / (square * radius)
    weight = scale[..., None] * (factor * factor * factor)
    slope = (-6 * scale / square)[..., None] * (factor * factor)
    grad = slope[..., None] * delta

    participating_mass = np.where(active, mass, 0)
    terms = weight * participating_mass[:, None, :]
    density = np.sum(np.sort(terms, axis=-1), axis=-1)
    pressure = sph_pressure(density, np.asarray(reference_density, dtype=dtype),
                            np.asarray(pressure_coefficient, dtype=dtype), active, eos=eos)
    first, second = np.triu_indices(size, 1)
    ids = np.stack((first, second), axis=-1).astype(np.int32)
    pair = np.broadcast_to(ids, (nenv, *ids.shape))
    pair_valid = neighbor[:, first, second] | neighbor[:, second, first]
    coefficient = np.divide(pressure, density * density, out=np.zeros_like(density), where=active)
    difference = (coefficient[:, first, None] * grad[:, first, second]
                  - coefficient[:, second, None] * grad[:, second, first])
    product = participating_mass[:, first] * participating_mass[:, second]
    force_i = -product[..., None] * difference
    pair_force = np.stack((force_i, -force_i), axis=2)
    force, count = sph_pair_force_gather(pair, force_i, pair_valid, size)
    applied = np.broadcast_to(np.asarray(external_force, dtype=dtype), pos.shape)
    total_force = force + np.where(active[..., None], applied, 0)
    new_pos, new_vel, bad_mass = sph_particle_step(pos, vel, mass, total_force, 0, dt, valid)
    return dict(neighbor_valid=neighbor, weight=weight, grad=grad, density=density, pressure=pressure,
                pair=pair, pair_valid=pair_valid, pair_force=pair_force, force=force, count=count,
                total_force=total_force, pos=new_pos, vel=new_vel, bad_mass=bad_mass)
