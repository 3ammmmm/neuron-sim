"""Conservative periodic SPH resampling and next-frame neighborhood."""

import numpy as np

from neuron_sim.sph.boundary.sph_periodic_remap.static import BINDING as BINDING


def _divide(amount, total):
    return np.divide(amount, total, out=np.zeros_like(amount), where=total > 0)


def sph_periodic_remap(pos, vel, mass, valid, particle_id, target_pos, target_valid,
                       origin, box_size, periodic, smoothing_length):
    """Transfer (E,S) particles to (E,T) samples in a shared xyz box.

    Each (env,source,target) slot records one source ID or -1. Displacements
    are wrapped first minus wrapped second, preserving sign at half a box.
    Only supported edges have nonzero weights; each covered source sends
    its entire mass and momentum. Uncovered sources remain in the ledger.
    No received particles means committed=False, not a replacement cloud.
    Neighbor slots (env,i,j) include self once and use local target IDs.
    """
    dtype = np.asarray(pos).dtype
    valid = np.asarray(valid, bool)
    target_valid = np.asarray(target_valid, bool)
    if dtype not in (np.float32, np.float64) or valid.ndim != 2:
        raise ValueError('expected float32/64 pos and valid (E,S)')
    if target_valid.ndim != 2 or len(target_valid) != len(valid):
        raise ValueError('expected target_valid (E,T)')
    origin = np.asarray(origin, dtype)
    length = np.asarray(box_size, dtype)
    periodic = np.asarray(periodic, bool)
    if origin.shape != (3,) or length.shape != (3,) or periodic.shape != (3,):
        raise ValueError('expected shared xyz origin, box_size and periodic')
    if not np.all(np.isfinite(origin) & np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite origin and positive finite box_size')
    radius = np.asarray(smoothing_length, dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite scalar smoothing_length')
    radius2 = radius * radius

    def field(values, mask, components=()):
        values = np.asarray(values, dtype)
        if values.shape != (*mask.shape, *components) or not np.isfinite(values[mask]).all():
            raise ValueError('invalid field shape or nonfinite active value')
        return np.where(mask[..., None] if components else mask, values, 0)

    def wrap(values, mask):
        points = field(values, mask, (3,))
        upper = origin + length
        outside = periodic & ((points < origin) | (points >= upper))
        wrapped = origin + (points - origin) % length
        return np.where(outside, np.where((points == upper) | (wrapped >= upper), origin, wrapped), points)

    def support(first, second, enabled):
        delta = first[:, :, None] - second[:, None, :]
        shift = periodic & (np.abs(delta) > length / 2)
        delta -= np.where(shift, np.copysign(length, delta), 0)
        squared = np.sum(delta * delta, axis=-1)
        edge = enabled & (squared < radius2)
        base = np.where(edge, (radius2 - squared) / radius2, 0)
        return edge, np.where(edge[..., None], delta, 0), base * base * base

    source = wrap(pos, valid)
    target = wrap(target_pos, target_valid)
    mass = field(mass, valid)
    if np.any(mass[valid] <= 0):
        raise ValueError('active mass must be positive')
    momentum = mass[..., None] * field(vel, valid, (3,))
    ids = np.asarray(particle_id)
    if ids.shape != valid.shape or ids.dtype.kind != 'i' or np.any(ids[valid] < 0):
        raise ValueError('expected nonnegative signed particle_id for active sources')
    ids = np.where(valid, ids.astype(np.int64), -1)
    order = np.argsort(ids, axis=1)
    env = np.arange(len(valid))[:, None]
    sorted_ids = ids[env, order]
    if np.any((sorted_ids[:, 1:] >= 0) & (sorted_ids[:, 1:] == sorted_ids[:, :-1])):
        raise ValueError('duplicate active particle_id within environment')

    edge, displacement, kernel = support(source, target, valid[:, :, None] & target_valid[:, None, :])
    weights = _divide(kernel, kernel.sum(axis=2, keepdims=True))
    covered = edge.any(axis=2)
    missing = valid & ~covered
    received = edge.any(axis=1)
    amounts = np.concatenate((mass[..., None], momentum), axis=2)[env, order]
    transferred = weights[env, order].swapaxes(1, 2) @ amounts
    remainder = np.where(missing[env, order, None], amounts, 0).sum(axis=1)
    new_mass = transferred[..., 0]
    new_momentum = transferred[..., 1:]
    neighbors, offsets, influence = support(target, target, received[:, :, None] & received[:, None, :])
    neighbor_id = np.where(neighbors, np.arange(target.shape[1], dtype=np.int32), -1)
    scale = dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    density = scale * (influence * new_mass[:, None, :]).sum(axis=2)
    return dict(source_id=np.where(edge, ids[..., None], -1), displacement=displacement,
                source_weight=weights, source_covered=covered, unallocated=missing,
                unallocated_mass=remainder[:, 0], unallocated_momentum=remainder[:, 1:],
                committed=received.any(axis=1), pos=np.where(received[..., None], target, 0),
                valid=received, mass=new_mass, momentum=new_momentum, vel=_divide(new_momentum, new_mass[..., None]),
                neighbor_id=neighbor_id, neighbor_valid=neighbors, neighbor_displacement=offsets, density=density)


run = sph_periodic_remap
