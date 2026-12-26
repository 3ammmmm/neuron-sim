"""Fixed-slot, material-local MPM coarsening on a trilinear grid."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles

OK, EMPTY, BAD_REQUEST, DUPLICATE, BAD_SOURCE, HISTORY_CONFLICT = range(6)


class Result(NamedTuple):
    particles: Particles
    particle_id: np.ndarray
    particle_fraction: np.ndarray
    target_slot: np.ndarray
    retired: np.ndarray
    reason: np.ndarray


def mpm_material_coarsen(particles, particle_id, particle_fraction, cell, material, count,
                         origin=(0, 0, 0), spacing=1):
    """Reduce each requested (xyz cell, material) to count survivors, atomically.

    Requests have axes (env, request), with an extra xyz axis for cell. Live IDs
    are unique per environment. Fraction is species mass / particle mass, with
    optional trailing channels. Sort by ID and send rank r to rank r % count.
    Each destination requires identical deformation gradients and history.
    A duplicate request, empty bucket, impossible count, bad source or conflict
    leaves the entire bucket intact. Equal count is a successful no-op.

    target_slot maps original slots to final slots (self if unchanged, -1 for
    inactive inputs). Retired fields are zero except ID = -1. reason is per
    request. Affine carries the centered velocity-position moment, including
    trilinear stencil covariance; unobservable columns retain mean slopes.
    """
    position, velocity, mass, volume, phase, valid, gradient, affine, history = particles
    dtype = mass.dtype
    real = (position, velocity, volume, gradient, affine, history, particle_fraction)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in real):
        raise TypeError('expected shared float32 or float64 precision')
    if valid.dtype != np.bool_ or any(
        field.dtype.kind != 'i' for field in (particle_id, phase, cell, material, count)
    ):
        raise TypeError('expected boolean validity and signed integer labels and counts')
    shape = mass.shape
    if (mass.ndim != 2 or any(field.shape != shape for field in (volume, valid, phase, particle_id))
            or position.shape != (*shape, 3) or velocity.shape != position.shape
            or gradient.shape != (*shape, 3, 3) or affine.shape != gradient.shape
            or history.shape[:2] != shape or particle_fraction.shape[:2] != shape
            or count.ndim != 2 or len(count) != len(mass) or material.shape != count.shape
            or cell.shape != (*count.shape, 3)):
        raise ValueError('inconsistent particle or request axes')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if (origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('expected finite xyz origin and positive scalar or xyz spacing')
    ids = np.sort(np.where(valid, particle_id, -1), axis=1)
    if (np.any(particle_id[valid] < 0) or np.any((ids[:, 1:] >= 0) & (ids[:, 1:] == ids[:, :-1]))
            or not np.isfinite(position[valid]).all()):
        raise ValueError('live particles need unique nonnegative IDs and finite positions')

    coord = (np.where(valid[..., None], position, origin) - origin) / spacing
    address = np.floor(coord)
    owned = valid[:, None] & (phase[:, None] == material[..., None])
    owned &= (address[:, None] == cell[..., None, :]).all(axis=-1)
    size = owned.sum(axis=-1)
    same = (material[:, :, None] == material[:, None]) & (cell[:, :, None] == cell[:, None]).all(axis=-1)
    reason = np.select([same.sum(axis=-1) > 1, (material < 0) | (count <= 0), size == 0, count > size],
                       [DUPLICATE, BAD_REQUEST, EMPTY, BAD_REQUEST], default=OK)
    reducing = (reason == OK) & (size > count)
    env, request, slot = np.nonzero(owned & reducing[..., None])
    order = np.lexsort((particle_id[env, slot], request, env))
    env, request, slot = env[order], request[order], slot[order]
    group = env, request
    source = env, slot
    row = np.arange(len(slot))
    lengths = np.where(reducing, size, 0)
    start = (lengths.cumsum().reshape(count.shape) - lengths)[group]
    target = env, slot[start + (row - start) % count[group]]

    def all_channels(mask):
        return mask.all(axis=tuple(range(1, mask.ndim)))

    compatible = all_channels(gradient[source] == gradient[target]) & all_channels(history[source] == history[target])
    reason[env[~compatible], request[~compatible]] = HISTORY_CONFLICT
    fraction = particle_fraction[source]
    usable = (mass[source] > 0) & (volume[source] > 0) & np.isfinite(mass[source])
    usable &= all_channels((fraction >= 0) & (fraction <= 1))
    for field in (velocity, volume, gradient, affine, history):
        usable &= all_channels(np.isfinite(field[source]))
    reason[env[~usable], request[~usable]] = BAD_SOURCE

    mapping = np.where(valid, np.arange(shape[1]), -1)
    accepted = reason[group] == OK
    mapping[env[accepted], slot[accepted]] = target[1][accepted]
    retired = valid & (mapping != np.arange(shape[1]))
    merged = np.zeros_like(valid)
    moved = accepted & (slot != target[1])
    merged[env[moved], target[1][moved]] = True
    take = accepted & merged[target]
    source = env[take], slot[take]
    target = env[take], target[1][take]

    def total(values):
        result = np.zeros((*shape, *values.shape[1:]), dtype=dtype)
        np.add.at(result, target, values)
        return result

    amount = mass[source]
    new_mass = total(amount)

    def mean(values):
        broadcast = (-1,) + (1,) * (values.ndim - 1)
        sums = total(values * amount.reshape(broadcast))
        sums[merged] /= new_mass[merged].reshape(broadcast)
        return sums

    center = mean(position[source] - position[target])
    center[merged] += position[merged]
    speed = mean(velocity[source] - velocity[target])
    speed[merged] += velocity[merged]
    offset = position[source] - center[target]
    delta = velocity[source] - speed[target]
    local = coord[source] - address[source]
    variance = local * (1 - local) * spacing**2
    moment = mean(variance + offset**2)
    cross = mean(affine[source] * variance[:, None, :] + delta[:, :, None] * offset[:, None, :])
    slope = np.divide(cross, moment[:, :, None, :], out=mean(affine[source]), where=moment[:, :, None, :] > 0)

    output = Particles(*(field.copy() for field in particles))
    new_id = particle_id.copy()
    new_fraction = particle_fraction.copy()
    for field in (*output, new_fraction):
        field[retired] = 0
    new_id[retired] = -1
    output.particle_mass[merged] = new_mass[merged]
    output.volume[merged] = total(volume[source])[merged]
    output.particle_position[merged] = center[merged]
    output.particle_velocity[merged] = speed[merged]
    output.affine[merged] = slope[merged]
    new_fraction[merged] = np.minimum(mean(fraction[take])[merged], 1)
    return Result(output, new_id, new_fraction, mapping, retired, reason)
