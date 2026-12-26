"""Conservative moving-wall SPH heat exchange."""

import numpy as np

from neuron_sim.sph.boundary.sph_moving_wall_heat.static import BINDING as BINDING


def sph_moving_wall_heat(
    pos, temperature, heat_capacity, volume, valid, boundary_pos, boundary_volume,
    boundary_valid, wall_id, wall_temperature, wall_capacity, wall_conductivity,
    wall_fixed, wall_valid, dt, smoothing_length, iterations,
):
    """Advance one frame from current world positions, without mutating inputs.

    Particle, sample and wall fields are (E,N), (E,B), (E,W); positions
    append xyz. dt is scalar or (E,); radius and sweep count are static.
    Each (E,N,B) slot represents one particle/sample, even for shared walls.
    pair_valid denotes geometric contact; conductivity is effective interface k.
    Capacities are total J/K, volumes are m/rho. Pair heat enters the fluid;
    wall_heat enters the wall; external_heat supplies fixed walls (J this frame).
    Withdrawn or isolated endpoints keep their temperature and book no heat.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    dtype = pos.dtype
    count = len(pos)

    def field(value, shape, kind=dtype):
        array = np.asarray(value, dtype=kind)
        if array.shape != shape:
            raise ValueError(f'expected {shape}, got {array.shape}')
        return array

    boundary_pos = np.asarray(boundary_pos, dtype)
    wall_temperature = np.asarray(wall_temperature, dtype)
    if (boundary_pos.ndim != 3 or boundary_pos.shape[-1] != 3 or wall_temperature.ndim != 2
            or not count == len(boundary_pos) == len(wall_temperature)):
        raise ValueError('expected boundary_pos (E,B,3) and wall_temperature (E,W)')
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
    wall_fixed = field(wall_fixed, walls, bool)
    wall_valid = field(wall_valid, walls, bool)
    radius = field(smoothing_length, ())
    step = np.asarray(dt, dtype)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (count,)) or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected nonnegative finite dt scalar or (E,)')
    step = np.broadcast_to(step, (count,))
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if wall_id.dtype.kind not in 'iu' or np.any(boundary_valid & ((wall_id < 0) | (wall_id >= walls[1]))):
        raise ValueError('expected local integer wall_id for each enabled sample')
    finite = wall_valid & ~wall_fixed
    for values, mask in ((heat_capacity, valid), (volume, valid), (wall_capacity, finite)):
        if np.any(~np.isfinite(values[mask]) | (values[mask] <= 0)):
            raise ValueError('expected finite positive capacity and volume')
    if np.any(~np.isfinite(wall_conductivity[wall_valid]) | (wall_conductivity[wall_valid] < 0)):
        raise ValueError('expected finite nonnegative wall conductivity')

    enabled = boundary_valid.copy()
    rows, slots = np.nonzero(enabled)
    enabled[rows, slots] = wall_valid[rows, wall_id[rows, slots]]
    if np.any(~np.isfinite(boundary_volume[enabled]) | (boundary_volume[enabled] <= 0)):
        raise ValueError('expected finite positive sample volume')
    for values, mask in ((pos, valid), (temperature, valid), (boundary_pos, enabled), (wall_temperature, wall_valid)):
        if not np.isfinite(values[mask]).all():
            raise ValueError('expected finite active coordinates and temperatures')
    env, particle, sample = np.nonzero(valid[:, :, None] & enabled[:, None, :])
    delta = pos[env, particle] - boundary_pos[env, sample]
    distance = np.sqrt(np.sum(delta * delta, axis=1))
    inside = distance < radius
    env, particle, sample = env[inside], particle[inside], sample[inside]
    fluid = env, particle
    wall = env, wall_id[env, sample]
    pair = env, particle, sample
    shape = (*particles, samples[1])
    pair_valid = np.zeros(shape, bool)
    pair_valid[pair] = True
    conductance = np.zeros(shape, dtype)
    kernel = dtype.type(45 / np.pi) / radius**6 * (radius - distance[inside])
    conductance[pair] = wall_conductivity[wall] * volume[fluid] * boundary_volume[env, sample] * kernel
    weight = step[env] * conductance[pair]

    def max_degree(shape, index, free, capacity):
        degree = np.zeros(shape, dtype)
        np.add.at(degree, index, weight)
        degree[~free] = 0
        degree[free] /= capacity[free]
        return degree.max(axis=1, initial=0)

    largest = np.maximum(max_degree(particles, fluid, valid, heat_capacity),
                         max_degree(walls, wall, finite, wall_capacity))
    relax = (1 / (1 + 2 * largest))[env]
    updated = temperature.copy()
    wall_updated = wall_temperature.copy()
    fluid_heat = np.zeros(particles, dtype)
    wall_heat = np.zeros(walls, dtype)
    exchange = np.zeros_like(weight)
    for _ in range(iterations):
        exchange += relax * (weight * (wall_updated[wall] - updated[fluid]) - exchange)
        fluid_heat.fill(0)
        wall_heat.fill(0)
        np.add.at(fluid_heat, fluid, exchange)
        np.add.at(wall_heat, wall, -exchange)
        moving = valid & (fluid_heat != 0)
        storing = finite & (wall_heat != 0)
        updated[:] = temperature
        wall_updated[:] = wall_temperature
        updated[moving] += fluid_heat[moving] / heat_capacity[moving]
        wall_updated[storing] += wall_heat[storing] / wall_capacity[storing]

    pair_heat = np.zeros(shape, dtype)
    pair_heat[pair] = exchange
    return dict(pair_valid=pair_valid, pair_conductance=conductance, pair_heat=pair_heat,
                fluid_heat=fluid_heat, wall_heat=wall_heat, external_heat=np.where(wall_fixed, -wall_heat, 0),
                temperature=updated, wall_temperature=wall_updated)
