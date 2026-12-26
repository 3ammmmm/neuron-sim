"""Conservative, fixed-slot MPM cell resampling."""

from typing import NamedTuple

import numpy as np


class Particles(NamedTuple):
    particle_position: np.ndarray
    particle_velocity: np.ndarray
    particle_mass: np.ndarray
    volume: np.ndarray
    material: np.ndarray
    particle_valid: np.ndarray
    deformation_gradient: np.ndarray
    affine: np.ndarray
    history: np.ndarray


class Result(NamedTuple):
    particles: Particles
    source_weight: np.ndarray
    occupancy: np.ndarray
    unhandled: np.ndarray


def _belongs(index, membership):
    in_range = (index >= 0) & (index < membership.shape[-1])
    env, request = np.nonzero(in_range)[:2]
    accepted = np.zeros_like(in_range)
    accepted[in_range] = membership[env, request, index[in_range]]
    return accepted


def mpm_cell_resample(particles, cell, material, count, target_slot, target_position, candidate,
                      origin=(0, 0, 0), spacing=1):
    """Replace each requested (floor((x-origin)/spacing), material) group atomically.

    Particle fields start with (env, particle); history can have any trailing shape.
    Each (env, request) has an xyz cell, material and desired positive count.
    Use the first count entries of target_slot (..., target) and target_position
    (..., target, xyz). candidate (..., target, edge) lists original particle
    slots, padded with -1. Only the first occurrence per target gets weight.
    All live sources must be covered, each target supported and in-cell, and
    destinations free or owned by the group. Duplicate requests or competing
    valid claims fail together. Failures retain input occupancy and zero weights.

    Each source partitions its mass and volume by inverse (1 + squared distance
    in cell units). Intensive fields use transferred mass fractions. Remove the
    group mean affine velocity increment to conserve momentum even if the new
    mass centroid moves. Retired records are zeroed; inputs are never modified.
    """
    position, velocity, mass, volume, phase, valid, gradient, affine, history = particles
    dtype = mass.dtype
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all() or not (
        np.isfinite(spacing).all() and (spacing > 0).all()
    ):
        raise ValueError('expected finite xyz origin and positive finite scalar or xyz spacing')
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (position, velocity, volume, gradient, affine, history, target_position)
    ):
        raise TypeError('real fields must share float32 or float64 precision')
    if valid.dtype != np.bool_ or any(
        field.dtype.kind != 'i' for field in (phase, cell, material, count, target_slot, candidate)
    ):
        raise TypeError('expected boolean validity and signed integer labels, counts and indices')
    nenv, _ = mass.shape
    batch, requests, width = target_slot.shape
    if (batch != nenv or valid.shape != mass.shape or phase.shape != mass.shape or volume.shape != mass.shape
            or position.shape != (*mass.shape, 3) or velocity.shape != position.shape
            or gradient.shape != (*mass.shape, 3, 3) or affine.shape != gradient.shape
            or history.shape[:2] != mass.shape
            or material.shape != (nenv, requests) or count.shape != material.shape or cell.shape != (*count.shape, 3)
            or target_position.shape != (*target_slot.shape, 3) or candidate.ndim != 4
            or candidate.shape[:3] != target_slot.shape):
        raise ValueError('inconsistent particle, request, target or candidate axes')

    address = np.floor((np.where(valid[..., None], position, origin) - origin) / spacing)
    owned = valid[:, None] & (phase[:, None] == material[..., None])
    owned &= (address[:, None] == cell[..., None, :]).all(axis=-1)
    occupancy = owned.sum(axis=-1, dtype=np.int32)
    same = (cell[:, :, None] == cell[:, None]).all(axis=-1) & (material[:, :, None] == material[:, None])
    ready = (same.sum(axis=-1) == 1) & (count > 0) & (count <= width) & (material >= 0)
    live = np.arange(width) < count[..., None]
    target = np.where(live[..., None], target_position, origin)
    inside = (np.floor((target - origin) / spacing) == cell[..., None, :]).all(axis=-1)
    allowed = owned | ~valid[:, None]
    slots = _belongs(target_slot, allowed)
    ready &= (~live | (inside & slots)).all(axis=-1)

    listed = live[..., None] & (candidate != -1)
    edge = listed & _belongs(candidate, owned)
    ready &= (~listed | edge).all(axis=(-1, -2)) & (~live | edge.any(axis=-1)).all(axis=-1)
    for index in range(1, candidate.shape[-1]):
        edge[..., index] &= ~(candidate[..., :index] == candidate[..., index, None]).any(axis=-1)

    covered = np.zeros_like(owned)
    covered[(*np.nonzero(edge)[:2], candidate[edge])] = True
    ready &= (~owned | (covered & (mass[:, None] > 0) & (volume[:, None] > 0))).all(axis=-1)
    claims = np.zeros_like(mass, dtype=np.int32)
    planned = live & ready[..., None]
    plan_env, plan_request, _ = np.nonzero(planned)
    keys = plan_env, target_slot[planned]
    np.add.at(claims, keys, 1)
    conflict = claims[keys] > 1
    ready[plan_env[conflict], plan_request[conflict]] = False

    edge &= ready[..., None, None]
    env, request, row, _ = np.nonzero(edge)
    source = candidate[edge]
    src = env, source
    dst = env, request, row
    group_src = env, request, source
    offset = target[dst] - position[src]
    score = 1 / (1 + np.square(offset / spacing).sum(axis=-1))
    total = np.zeros(owned.shape, dtype=dtype)
    np.add.at(total, group_src, score)
    weight = np.zeros(candidate.shape, dtype=dtype)
    weight[edge] = score / total[group_src]
    amount = weight[edge] * mass[src]

    def gather(value):
        result = np.zeros((*target_slot.shape, *value.shape[1:]), dtype=dtype)
        np.add.at(result, dst, value)
        return result

    new_mass = gather(amount)
    new_volume = gather(weight[edge] * volume[src])
    increment = (affine[src] @ offset[..., None])[..., 0]
    delta = gather(amount[:, None] * increment).sum(axis=2)
    group_mass = new_mass.sum(axis=2)
    correction = delta / np.where(group_mass > 0, group_mass, 1)[..., None]
    fraction = amount / new_mass[dst]

    def average(value):
        return gather(value * fraction.reshape((-1,) + (1,) * (value.ndim - 1)))

    new_velocity = average(velocity[src] + increment) - correction[..., None, :]
    commit = live & ready[..., None]
    destination = np.nonzero(commit)[0], target_slot[commit]
    retired = (owned & ready[..., None]).any(axis=1)
    output = Particles(*(field.copy() for field in particles))
    values = (target, new_velocity, new_mass, new_volume, np.broadcast_to(material[..., None], live.shape),
              commit, average(gradient[src]), average(affine[src]), average(history[src]))
    for field, value in zip(output, values, strict=True):
        field[retired] = 0
        field[destination] = value[commit]
    occupancy[ready] = count[ready]
    return Result(output, weight, occupancy, ~ready)
