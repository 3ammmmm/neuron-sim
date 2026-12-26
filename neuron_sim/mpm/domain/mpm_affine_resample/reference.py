"""Fixed-slot APIC split/merge with trilinear particle mass moments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil, particle_to_grid
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles


class Result(NamedTuple):
    particles: Particles
    unhandled: np.ndarray
    center: np.ndarray
    velocity: np.ndarray
    source_moment: np.ndarray
    target_moment: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray


def _fit(cross, moment):
    """Match velocity-position moments, prioritizing their antisymmetric part."""
    values, axes = np.linalg.eigh(moment)
    observed = values > 3 * np.finfo(values.dtype).eps * values[..., -1:]
    inverse = np.divide(1, values, out=np.zeros_like(values), where=observed)
    transpose = axes.swapaxes(-1, -2)
    missing = (axes * ~observed[..., None, :]) @ transpose
    return (cross - missing @ cross.swapaxes(-1, -2)) @ ((axes * inverse[..., None, :]) @ transpose)


def mpm_affine_resample(particles, source_slot, target_slot, target_weight, offset, grid_shape,
                        origin=(0, 0, 0), spacing=1):
    """Replace independent same-material groups, then scatter the entire new state.

    source_slot and target_slot have axes (env, request, slot), possibly different
    widths. Pad sources with -1 and targets with zero weight. Positive weights
    require distinct available slots and are normalized per request. Physical xyz
    offsets are recentered to preserve the source centroid. A group may reuse its
    own slots. Competing valid source or destination claims reject all claimants.

    Moments about the group center include each particle's trilinear stencil
    covariance. Fit one common gradient to the incoming centered momentum moment
    using the outgoing mass moment. In its eigenbasis a missing column cannot
    carry momentum: subtract its transpose from the observable columns to retain
    angular momentum. Null-null spin is lost. Failed diagnostics are zero.
    """
    position, velocity, mass, volume, material, valid, gradient, affine, history = particles
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (position, velocity, volume, gradient, affine, history, target_weight, offset)
    ):
        raise TypeError('expected shared float32 or float64 precision')
    if valid.dtype != np.bool_ or any(field.dtype.kind != 'i' for field in (material, source_slot, target_slot)):
        raise TypeError('expected boolean validity and signed material and slot indices')
    if (mass.ndim != 2 or mass.shape != valid.shape or material.shape != mass.shape or volume.shape != mass.shape
            or history.shape[:2] != mass.shape or position.shape != (*mass.shape, 3) or velocity.shape != position.shape
            or gradient.shape != (*position.shape, 3) or affine.shape != gradient.shape
            or source_slot.ndim != 3 or target_slot.ndim != 3 or source_slot.shape[:2] != target_slot.shape[:2]
            or len(source_slot) != len(mass) or target_weight.shape != target_slot.shape
            or offset.shape != (*target_slot.shape, 3)):
        raise ValueError('inconsistent particle or request axes')

    def covariance(points, live):
        _, weights, delta, scale = _stencil(points, live, origin, spacing, grid_shape)
        diagonal = (weights[..., None] * (delta * scale) ** 2).sum(axis=-2)
        return weights.any(axis=-1), diagonal[..., None, :] * np.eye(3, dtype=dtype)

    inside, intrinsic = covariance(position, valid)
    capacity = mass.shape[1]
    groups = source_slot.shape[:2]
    listed = source_slot != -1
    active = target_weight > 0
    ready = listed.any(axis=-1) & active.any(axis=-1)
    ready &= (np.isfinite(target_weight) & (target_weight >= 0)).all(axis=-1)
    ready &= (~active | np.isfinite(offset).all(axis=-1)).all(axis=-1)
    ready &= ((source_slot >= -1) & (source_slot < capacity)).all(axis=-1)
    ready &= (~active | ((target_slot >= 0) & (target_slot < capacity))).all(axis=-1)

    def indices(slots, mask):
        selected = mask & ready[..., None]
        env, request, row = np.nonzero(selected)
        return (env, request), (env, slots[selected]), (env, request, row)

    src_group, src, _ = indices(source_slot, listed)
    dst_group, dst, _ = indices(target_slot, active)
    phase = np.full(groups, -1, dtype=material.dtype)
    np.maximum.at(phase, src_group, material[src])
    usable = inside[src] & (mass[src] > 0) & (volume[src] > 0) & (material[src] >= 0)
    usable &= np.isfinite(mass[src]) & np.isfinite(volume[src])
    np.logical_and.at(ready, src_group, usable & (material[src] == phase[src_group]))
    own = (source_slot[dst_group] == dst[1][:, None]).any(axis=-1)
    np.logical_and.at(ready, dst_group, ~valid[dst] | own)
    src_group, src, _ = indices(source_slot, listed)
    dst_group, dst, rows = indices(target_slot, active)

    def reduce_group(index, values):
        total = np.zeros((*groups, *values.shape[1:]), dtype=dtype)
        np.add.at(total, index, values)
        return total

    def weighted(weights, values):
        return weights.reshape((-1,) + (1,) * (values.ndim - 1)) * values

    amount = mass[src]
    total = reduce_group(src_group, amount)
    fraction = amount / total[src_group]

    def average(field):
        return reduce_group(src_group, weighted(fraction, field[src]))

    anchor = np.full(groups, capacity, dtype=np.intp)
    np.minimum.at(anchor, src_group, src[1])

    def centered_mean(field):
        base = np.zeros((*groups, 3), dtype=dtype)
        base[ready] = field[np.nonzero(ready)[0], anchor[ready]]
        return base + reduce_group(src_group, weighted(fraction, field[src] - base[src_group]))

    center = centered_mean(position)
    mean = centered_mean(velocity)
    share = target_weight[rows] / reduce_group(dst_group, target_weight[rows])[dst_group]
    relative = offset[rows] - reduce_group(dst_group, weighted(share, offset[rows]))[dst_group]
    points = center[dst_group] + relative
    relative = points - center[dst_group]
    supported, local = covariance(points[:, None], ready[dst_group][:, None])
    np.logical_and.at(ready, dst_group, supported[:, 0])
    conflicts = np.zeros(groups, dtype=bool)
    for group, slots in ((src_group, src), (dst_group, dst)):
        claims = np.zeros_like(mass, dtype=np.int32)
        np.add.at(claims, slots, ready[group])
        np.logical_or.at(conflicts, group, claims[slots] > 1)
    ready &= ~conflicts

    def outer(left, right):
        return left[..., :, None] * right[..., None, :]

    displacement = position[src] - center[src_group]
    before = reduce_group(src_group, weighted(amount, intrinsic[src] + outer(displacement, displacement)))
    momentum = affine[src] @ intrinsic[src] + outer(velocity[src] - mean[src_group], displacement)
    cross = reduce_group(src_group, weighted(amount, momentum))
    new_mass = share * total[dst_group]
    after = reduce_group(dst_group, weighted(new_mass, local[:, 0] + outer(relative, relative)))
    keep = ready[dst_group]
    destination = tuple(axis[keep] for axis in dst)
    group = tuple(axis[keep] for axis in dst_group)
    fitted = np.zeros_like(after)
    fitted[ready] = _fit(cross[ready], after[ready])
    new_velocity = mean[group] + (fitted[group] @ relative[keep, :, None])[..., 0]
    new_volume = share[keep] * reduce_group(src_group, volume[src])[group]
    values = (points[keep], new_velocity, new_mass[keep], new_volume, phase[group], True,
              average(gradient)[group], fitted[group], average(history)[group])
    output = Particles(*(field.copy() for field in particles))
    retired = tuple(axis[ready[src_group]] for axis in src)
    for field, value in zip(output, values, strict=True):
        field[retired] = 0
        field[destination] = value
    for diagnostic in (center, mean, before, after):
        diagnostic[~ready] = 0
    grid = particle_to_grid(output.particle_position, output.particle_mass, output.particle_velocity,
                            output.affine, output.particle_valid, origin, spacing, grid_shape)
    return Result(output, ~ready, center, mean, before, after, *grid)
