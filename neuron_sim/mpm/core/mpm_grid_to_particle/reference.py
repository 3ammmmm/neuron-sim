"""Explicit-weight MPM grid-to-particle velocity interpolation."""

import numpy as np


def mpm_grid_to_particle(grid_velocity, node_index, weight, particle_valid, neighbor_valid):
    """Return velocities (env, particle, 3) in the grid's precision (m/s).

    grid_velocity (env, node, 3) is the output of mpm_grid_update: empty
    nodes already have zero velocity. Integer node_index, same-precision
    weight and boolean neighbor_valid have shape (env, particle, neighbor).
    Indices are local to each environment. Only nonzero-weight, valid slots
    of valid particles (boolean particle_valid, shape (env, particle)) need
    in-range indices. Sum as supplied, without renormalizing; an empty sum
    gives zero, including for invalid particles.
    """
    active = particle_valid[..., None] & neighbor_valid & (weight != 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_velocity.shape[1]):
        raise IndexError('active node index outside grid')

    velocity = np.zeros((*particle_valid.shape, 3), dtype=grid_velocity.dtype)
    contribution = weight[env, particle, slot, None] * grid_velocity[env, node]
    np.add.at(velocity, (env, particle), contribution)
    return velocity
