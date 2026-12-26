"""Force-free quadratic PIC transfer, using the MPM exchange axes.

Static: Cartesian node counts, origin, scalar or xyz spacing and the 27
offsets in xyz order (z fastest). Only the offsets, not the node addresses,
are shared across frames. Node = (x * ny + y) * nz + z.

Dynamic: particle mass/valid (env, particle), position/velocity with a final
xyz axis; node_index (int32), neighbor_valid (bool), weight (env, particle,
neighbor) and physical weight_gradient with a final xyz axis. Grid mass is
(env, node), momentum and velocity append xyz. Real fields share precision.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection

_OFFSETS = np.indices((3, 3, 3)).reshape(3, 27).T


class Transfer(NamedTuple):
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight: np.ndarray
    weight_gradient: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray
    particle_position: np.ndarray


def _stencil(position, active, origin, spacing, shape):
    dtype = position.dtype
    coord = (np.where(active[..., None], position, origin) - origin) / spacing
    overlap = active & ((coord >= -1.5) & (coord < shape.astype(dtype) + 0.5)).all(axis=-1)
    coord = np.where(overlap[..., None], coord, 0)
    base = np.floor(coord - 0.5).astype(np.intp)
    nodes = base[..., None, :] + _OFFSETS
    inside = overlap[..., None] & ((nodes >= 0) & (nodes < shape)).all(axis=-1)
    flat = (nodes[..., 0] * shape[1] + nodes[..., 1]) * shape[2] + nodes[..., 2]
    index = np.where(inside, flat, -1).astype(np.int32)

    delta = coord - (base + 1).astype(dtype)
    left, right = 0.5 - delta, 0.5 + delta
    basis = np.stack((0.5 * left**2, 0.75 - delta**2, 0.5 * right**2), axis=-2)
    slope = np.stack((-left, -2 * delta, right), axis=-2) / spacing
    axes = np.arange(3)
    factors = basis[..., _OFFSETS, axes]
    weight = factors.prod(axis=-1)
    gradient = slope[..., _OFFSETS, axes] * factors[..., [1, 2, 0]] * factors[..., [2, 0, 1]]
    return index, inside, np.where(inside, weight, 0), np.where(inside[..., None], gradient, 0)


def run(position, mass, velocity, valid, origin, spacing, grid_shape, dt):
    """Rebuild the stencil at the input position, then scatter, gather and advect.

    Zero extension: discard out-of-grid slots (-1, zero weight and gradient)
    without renormalizing, even for particles just outside the grid. At ties
    the first slot per axis is floor(coord - 1/2). Invalid and nonpositive
    mass particles or particles without support stay put with zero velocity.
    dt is scalar or per environment. All returned fields are fresh arrays.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or mass.dtype != dtype or velocity.dtype != dtype:
        raise TypeError('particle fields must share float32 or float64 precision')
    if valid.dtype != np.bool_ or valid.ndim != 2 or mass.shape != valid.shape:
        raise ValueError('expected boolean validity and mass on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape:
        raise ValueError('expected position and velocity on (env, particle, xyz)')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    count = int(shape[0]) * int(shape[1]) * int(shape[2])
    if count > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')

    active = valid & (mass > 0)
    index, inside, weight, gradient = _stencil(position, active, origin, spacing, shape.astype(np.intp))
    grid_mass = np.zeros((len(position), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    env, particle, slot = np.nonzero(weight > 0)
    target = env, index[env, particle, slot]
    amount = mass[env, particle] * weight[env, particle, slot]
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * velocity[env, particle])

    grid_velocity = mpm_grid_update(grid_mass, momentum, np.zeros_like(momentum), np.zeros(3, dtype=dtype), 0)
    recovered = mpm_grid_to_particle(grid_velocity, index, weight, active, inside)
    advanced = mpm_particle_advection(position, recovered, dt, active)
    return Transfer(index, inside, weight, gradient, grid_mass, momentum, grid_velocity, recovered, advanced)
