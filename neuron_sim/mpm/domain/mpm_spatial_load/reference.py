"""Spatially varying MPM body loads on a supplied particle stencil."""

import numpy as np


def mpm_spatial_load(
    position, mass, material, particle_valid, node_index, weight, neighbor_valid, momentum,
    center, half_extent, region_velocity, acceleration, gradient, region_material, enabled, time, dt,
):
    """Return particle force, grid force, grid impulse, updated momentum and region reaction impulse.

    Scalar particle fields have shape (env, particle), stencil fields append
    a slot axis. Momentum uses (env, node, 3). Region fields use (env, region);
    vectors append xyz and gradient appends (output axis, position axis).
    Reals share float32 or float64 precision. Time and dt are scalars.

    Sample once at time, holding the force fixed over dt. Each enabled closed
    box translates from center at region_velocity. Its field is acceleration
    + gradient @ (position - translated center). Material -1 matches all
    nonnegative particle IDs. Overlapping fields add independently.

    Only valid positive-mass particles with positive valid stencil support
    participate. Weights are not normalized; reactions oppose the impulse
    actually deposited even for clipped stencils.
    """
    time = mass.dtype.type(time)
    dt = mass.dtype.type(dt)
    active = (particle_valid & (mass > 0))[..., None] & neighbor_valid & (weight > 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= momentum.shape[1]):
        raise IndexError('active node index outside grid')

    support = np.where(active, weight, 0).sum(axis=-1)
    rows, points = np.nonzero(support > 0)
    phase = material[rows, points]
    if np.any(phase < 0):
        raise IndexError('negative active material')
    force = np.zeros_like(position)
    reaction = np.zeros_like(center)
    for region in range(center.shape[1]):
        target = region_material[rows, region]
        selected = enabled[rows, region] & ((target == -1) | (target == phase))
        batch, part = rows[selected], points[selected]
        current = center[batch, region] + time * region_velocity[batch, region]
        offset = position[batch, part] - current
        inside = np.all(np.abs(offset) <= half_extent[batch, region], axis=-1)
        batch, part = batch[inside], part[inside]
        field = acceleration[batch, region] + np.einsum('bij,bj->bi', gradient[batch, region], offset[inside])
        load = mass[batch, part, None] * field
        force[batch, part] += load
        np.add.at(reaction[:, region], batch, -dt * support[batch, part, None] * load)

    grid_force = np.zeros_like(momentum)
    np.add.at(grid_force, (env, node), weight[env, particle, slot, None] * force[env, particle])
    impulse = dt * grid_force
    updated = momentum.copy()
    np.add(momentum, impulse, out=updated, where=impulse != 0)
    return force, grid_force, impulse, updated, reaction
