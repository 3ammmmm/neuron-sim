"""Thermal ghosts for moving SPH samples in current world coordinates."""

import numpy as np

ADIABATIC, FIXED, FINITE = range(3)


def sph_wall_heat(pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume,
                  boundary_valid, wall_id, wall_temperature, wall_capacity, wall_conductivity,
                  wall_mode, wall_valid, pair, pair_valid, smoothing_length, dt, external_heat=None):
    """Exchange heat simultaneously, in the precision of pos (E,N,3).

    Fluid (E,N) and sample (E,B) volumes are effective m/rho. Each enabled
    pair (E,P,2) names a local fluid and sample; repeats count separately.
    wall_id (E,B) indexes wall fields (E,W). Capacities are total J/K;
    wall_conductivity is the effective interface conductivity. Supply new
    boundary_pos (E,B,3) and masks each frame. dt is scalar or (E,).

    For conductance G = k Vi Vb 45(h-r)/(pi h^6), reflect the G-weighted
    temperature about the wall. Half the ghost-to-fluid jump gives the
    flux across the half-distance to the wall. ADIABATIC copies the mean
    with no exchange. Unsupported ghosts are zero. Choose dt sum(G) <= C
    at each moving thermal endpoint for the explicit step.

    pair_heat and fluid_heat are inward joules; wall_heat is inward to
    each wall. FINITE stores it, FIXED adds it to the per-wall cumulative
    external_heat (initially zero, positive for heat removed from fluid).
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    dtype = pos.dtype

    def field(value, shape, kind=dtype):
        array = np.asarray(value, dtype=kind)
        if array.shape != shape:
            raise ValueError(f'expected {shape}, got {array.shape}')
        return array

    boundary_pos = np.asarray(boundary_pos, dtype)
    wall_temperature = np.asarray(wall_temperature, dtype)
    pair = np.asarray(pair)
    if (boundary_pos.ndim != 3 or boundary_pos.shape[-1] != 3 or wall_temperature.ndim != 2
            or pair.ndim != 3 or pair.shape[-1] != 2
            or not len(pos) == len(boundary_pos) == len(wall_temperature) == len(pair)):
        raise ValueError('expected boundary_pos (E,B,3), wall_temperature (E,W), pair (E,P,2)')
    particles, samples, walls = pos.shape[:2], boundary_pos.shape[:2], wall_temperature.shape
    temperature = field(temperature, particles)
    heat_capacity = field(heat_capacity, particles)
    volume = field(volume, particles)
    valid = field(valid, particles, bool)
    boundary_volume = field(boundary_volume, samples)
    boundary_valid = field(boundary_valid, samples, bool)
    wall_id = field(wall_id, samples, None)
    wall_capacity = field(wall_capacity, walls)
    wall_conductivity = field(wall_conductivity, walls)
    wall_mode = field(wall_mode, walls, None)
    wall_valid = field(wall_valid, walls, bool)
    pair_valid = field(pair_valid, pair.shape[:2], bool)
    ledger = np.zeros(walls, dtype) if external_heat is None else field(external_heat, walls).copy()
    radius = field(smoothing_length, ())
    step = np.asarray(dt, dtype)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (len(pos),)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (E,)')
    step = np.broadcast_to(step, (len(pos),))
    if any(array.dtype.kind not in 'iu' for array in (pair, wall_id, wall_mode)):
        raise ValueError('expected integer pair, wall_id and wall_mode')
    if np.any(boundary_valid & ((wall_id < 0) | (wall_id >= walls[1]))):
        raise ValueError('wall_id out of range')
    if np.any(wall_valid & ~np.isin(wall_mode, (ADIABATIC, FIXED, FINITE))):
        raise ValueError('unknown wall_mode')
    finite = wall_valid & (wall_mode == FINITE)
    for values, mask in ((heat_capacity, valid), (volume, valid), (boundary_volume, boundary_valid),
                         (wall_capacity, finite)):
        if np.any(mask & (~np.isfinite(values) | (values <= 0))):
            raise ValueError('active volumes and heat capacities must be finite and positive')
    if np.any(wall_valid & (~np.isfinite(wall_conductivity) | (wall_conductivity < 0))):
        raise ValueError('expected nonnegative finite conductivity')

    env, slot = np.nonzero(pair_valid)
    particle, sample = pair[env, slot].T
    if np.any((particle < 0) | (particle >= particles[1]) | (sample < 0) | (sample >= samples[1])):
        raise ValueError('pair endpoint out of range')
    enabled = valid[env, particle] & boundary_valid[env, sample]
    env, slot = env[enabled], slot[enabled]
    particle, sample = pair[env, slot].T
    owner = wall_id[env, sample]
    distance = np.linalg.norm(pos[env, particle] - boundary_pos[env, sample], axis=1)
    inside = wall_valid[env, owner] & (distance < radius)
    env, slot = env[inside], slot[inside]
    fluid, boundary, wall = (env, particle[inside]), (env, sample[inside]), (env, owner[inside])
    weight = volume[fluid] * (radius - distance[inside])
    total = np.zeros(samples, dtype)
    np.add.at(total, boundary, weight)
    origin = np.full_like(total, -np.inf)
    np.maximum.at(origin, boundary, temperature[fluid])
    origin[total == 0] = 0
    mean = np.zeros_like(total)
    np.add.at(mean, boundary, weight * (temperature[fluid] - origin[boundary]))
    np.divide(mean, total, out=mean, where=total > 0)
    mean += origin
    ghost = mean.copy()
    supported = np.nonzero(total > 0)
    owners = supported[0], wall_id[supported]
    ghost[supported] = np.where(wall_mode[owners] == ADIABATIC, mean[supported],
                                2 * wall_temperature[owners] - mean[supported])

    conductance = wall_conductivity[wall] * boundary_volume[boundary] * weight * (dtype.type(45 / np.pi) / radius**6)
    heat = step[env] * conductance * (ghost[boundary] - temperature[fluid]) * dtype.type(.5)
    heat[wall_mode[wall] == ADIABATIC] = 0
    pair_heat = np.zeros(pair_valid.shape, dtype)
    pair_heat[env, slot] = heat
    fluid_heat = np.zeros(particles, dtype)
    wall_heat = np.zeros(walls, dtype)
    np.add.at(fluid_heat, fluid, heat)
    np.add.at(wall_heat, wall, -heat)
    updated = temperature.copy()
    moving = fluid_heat != 0
    updated[moving] += fluid_heat[moving] / heat_capacity[moving]
    updated_wall = wall_temperature.copy()
    moving = finite & (wall_heat != 0)
    updated_wall[moving] += wall_heat[moving] / wall_capacity[moving]
    fixed = wall_valid & (wall_mode == FIXED) & (wall_heat != 0)
    ledger[fixed] += wall_heat[fixed]
    return dict(ghost_temperature=ghost, pair_heat=pair_heat, fluid_heat=fluid_heat, wall_heat=wall_heat,
                temperature=updated, wall_temperature=updated_wall, external_heat=ledger)
