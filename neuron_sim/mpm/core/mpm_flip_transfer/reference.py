"""Batched MPM PIC/FLIP transfer from two snapshots of the same grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection


class Transfer(NamedTuple):
    grid_delta: np.ndarray
    pic_velocity: np.ndarray
    flip_delta: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    updated: np.ndarray


def mpm_flip_transfer(position, velocity, node_index, weight, particle_valid, neighbor_valid, fixed,
                      grid_mass, grid_velocity_before, grid_velocity_after, flip_ratio, dt) -> Transfer:
    """Interpolate final grid velocity and the change since this frame's initial scatter.

    Particle masks and FLIP fraction [0, 1] use (env, particle); local node
    indices, weights and neighbor_valid append a slot axis. Grid mass uses
    (env, node). Positions and velocities append xyz to their respective
    shapes. Real arrays share precision; dt is scalar or per environment.

    Use supplied weights without renormalization. Only positive-mass nodes
    contribute. Invalid, fixed or unsupported particles keep both state
    arrays unchanged, with zero interpolants and updated=False.
    """
    occupied = grid_mass > 0
    grid_delta = np.zeros_like(grid_velocity_before)
    np.subtract(grid_velocity_after, grid_velocity_before, out=grid_delta, where=occupied[..., None])

    movable = particle_valid & ~fixed
    env, particle, slot = np.nonzero(movable[..., None] & neighbor_valid & (weight != 0))
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= grid_mass.shape[1]):
        raise IndexError('active node index outside grid')
    keep = occupied[env, node]
    env, particle, slot, node = env[keep], particle[keep], slot[keep], node[keep]
    coefficient = weight[env, particle, slot, None]
    pic_velocity = np.zeros_like(velocity)
    flip_delta = np.zeros_like(velocity)
    np.add.at(pic_velocity, (env, particle), coefficient * grid_velocity_after[env, node])
    np.add.at(flip_delta, (env, particle), coefficient * grid_delta[env, node])

    updated = np.zeros_like(movable)
    updated[env, particle] = True
    ratio = np.broadcast_to(np.asarray(flip_ratio, dtype=velocity.dtype), updated.shape)[updated, None]
    if not np.all((ratio >= 0) & (ratio <= 1)):
        raise ValueError('expected FLIP fraction in [0, 1] for updated particles')
    new_velocity = velocity.copy()
    flip_velocity = velocity[updated] + flip_delta[updated]
    new_velocity[updated] = (1 - ratio) * pic_velocity[updated] + ratio * flip_velocity
    new_position = mpm_particle_advection(position, new_velocity, dt, updated)
    return Transfer(grid_delta, pic_velocity, flip_delta, new_velocity, new_position, updated)
