"""Finite-grid quadratic PIC with partition of unity on surviving nodes."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil

INACTIVE, OUTSIDE, ZERO_WEIGHT, TRUNCATED, INTERIOR = range(5)


class Transfer(NamedTuple):
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight_sum: np.ndarray
    weight: np.ndarray
    status: np.ndarray
    updated: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray
    particle_position: np.ndarray


def run(position, mass, velocity, valid, origin, spacing, grid_shape, dt) -> Transfer:
    """Rebuild 27 slots per (env, particle) and advance with sampled velocity.

    Nodes are local to each environment, z fastest. Missing slots have index
    -1. neighbor_valid describes geometry, including zero basis values;
    weight_sum is the surviving sum before normalization. Invalid or nonpositive
    mass (INACTIVE), no nodes (OUTSIDE), and nodes but no positive weight
    (ZERO_WEIGHT) neither scatter nor commit. They keep position and velocity.
    TRUNCATED and INTERIOR commit even for zero velocity. Status describes
    input support, never a persistent disable bit. dt is scalar or per env.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or mass.dtype != dtype or velocity.dtype != dtype:
        raise TypeError('particle fields must share float32 or float64 precision')
    if valid.ndim != 2 or valid.dtype != np.bool_ or mass.shape != valid.shape:
        raise ValueError('expected mass and boolean validity on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape:
        raise ValueError('expected position and velocity on (env, particle, xyz)')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    count = prod(map(int, shape))
    if count > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')

    active = valid & (mass > 0)
    index, inside, weight, _ = _stencil(position, active, origin, spacing, shape.astype(np.intp))
    total = weight.sum(axis=-1)
    updated = total > 0
    np.divide(weight, total[..., None], out=weight, where=updated[..., None])
    status = np.select(
        [~active, ~inside.any(axis=-1), ~updated, inside.all(axis=-1)],
        [INACTIVE, OUTSIDE, ZERO_WEIGHT, INTERIOR], default=TRUNCATED,
    ).astype(np.uint8)

    grid_mass = np.zeros((len(position), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    env, particle, slot = np.nonzero(weight > 0)
    target = env, index[env, particle, slot]
    amount = weight[env, particle, slot] * mass[env, particle]
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * velocity[env, particle])

    speed = mpm_grid_update(grid_mass, momentum, np.zeros_like(momentum), np.zeros(3, dtype=dtype), 0)
    sampled = mpm_grid_to_particle(speed, index, weight, updated, inside)
    new_velocity = np.where(updated[..., None], sampled, velocity)
    advanced = mpm_particle_advection(position, new_velocity, dt, updated)
    return Transfer(index, inside, total, weight, status, updated, grid_mass, momentum, speed, new_velocity, advanced)
