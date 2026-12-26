"""Batched material-point refinement with environment-local slot allocation."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles


class Result(NamedTuple):
    particles: Particles
    child_slot: np.ndarray
    unhandled: np.ndarray


def mpm_particle_refine(particles, parent_slot, count, fraction, offset):
    """Split distinct live parents atomically within each environment.

    parent_slot and count have shape (env, request). Zero count disables a
    request. Read only the first count entries of fraction (env, request,
    child) and the corresponding physical xyz offsets. Positive fractions
    must sum to one within count machine epsilons and are renormalized.

    Child zero replaces its parent. Remaining children take ascending unused
    slots in request then child order. Invalid requests or insufficient space
    set unhandled for the entire environment. Unwritten indices are -1.
    """
    position, velocity, mass, volume, material, valid, gradient, affine, history = particles
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (position, velocity, volume, gradient, affine, history, fraction, offset)
    ):
        raise TypeError('real fields must share float32 or float64 precision')
    if valid.dtype != np.bool_ or any(field.dtype.kind != 'i' for field in (material, parent_slot, count)):
        raise TypeError('expected boolean validity and signed integer labels, indices and counts')
    nenv, capacity = mass.shape
    batch, requests, width = fraction.shape
    if (batch != nenv or count.shape != (nenv, requests) or parent_slot.shape != count.shape
            or offset.shape != (*fraction.shape, 3) or position.shape != (*mass.shape, 3)
            or velocity.shape != position.shape or gradient.shape != (*mass.shape, 3, 3)
            or affine.shape != gradient.shape or history.shape[:2] != mass.shape
            or any(field.shape != mass.shape for field in (material, valid, volume))):
        raise ValueError('inconsistent particle, request or child axes')

    enabled = count > 0
    in_range = (parent_slot >= 0) & (parent_slot < capacity)
    bad = (count < 0) | (count > width) | (enabled & ~in_range)
    request = np.nonzero(enabled & in_range)
    source = request[0], parent_slot[request]
    claims = np.zeros_like(mass, dtype=np.intp)
    np.add.at(claims, source, 1)
    usable = valid[source] & (claims[source] == 1) & (material[source] >= 0)
    for field in (mass, volume):
        usable &= np.isfinite(field[source]) & (field[source] > 0)
    bad[request] |= ~usable

    child = np.arange(width)
    live = child < count[..., None]
    positive = np.isfinite(fraction) & (fraction > 0) & (fraction <= 1)
    bad |= (live & ~(positive & np.isfinite(offset).all(axis=-1))).any(axis=-1)
    total = np.where(live & positive, fraction, 0).sum(axis=-1)
    bad |= enabled & (abs(total - 1) > count.astype(dtype) * np.finfo(dtype).eps)
    extra = live & (child > 0)
    needed = extra.sum(axis=(1, 2))
    unhandled = bad.any(axis=1) | (needed > (~valid).sum(axis=1))

    commit = live & ~unhandled[:, None, None]
    slots = np.full(fraction.shape, -1, dtype=np.intp)
    output = Particles(*(field.copy() for field in particles))
    if not commit.any():
        return Result(output, slots, unhandled)
    slots[commit & (child == 0)] = parent_slot[enabled & ~unhandled[:, None]]
    free = ~valid & ~unhandled[:, None]
    chosen = free & (free.cumsum(axis=1) <= needed[:, None])
    slots[commit & extra] = np.nonzero(chosen)[1]

    env, group, row = np.nonzero(commit)
    parent = env, parent_slot[env, group]
    target = env, slots[commit]
    share = fraction[commit] / total[env, group]
    relative = offset[env, group, row] - offset[env, group, 0]
    center = np.zeros((*count.shape, 3), dtype=dtype)
    np.add.at(center, (env, group), share[:, None] * relative)
    relative -= center[env, group]
    output.particle_position[target] = position[parent] + relative
    output.particle_velocity[target] = velocity[parent] + (affine[parent] @ relative[..., None])[..., 0]
    output.particle_mass[target] = mass[parent] * share
    output.volume[target] = volume[parent] * share
    for destination, original in zip(output[4:], particles[4:], strict=True):
        destination[target] = original[parent]
    return Result(output, slots, unhandled)
