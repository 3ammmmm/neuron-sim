"""Joint snapshot planning and conservative particle commit."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_joint_resample.static import BINDING as BINDING
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_material_coarsen.reference import mpm_material_coarsen
from neuron_sim.mpm.core.mpm_particle_grid import run as transfer
from neuron_sim.mpm.domain.mpm_particle_refine.reference import mpm_particle_refine

OK, EMPTY, INVALID, CONFLICT, INCOMPATIBLE, FULL = range(6)


class Result(NamedTuple):
    particles: Particles
    particle_id: np.ndarray
    particle_fraction: np.ndarray
    next_id: np.ndarray
    merge_target: np.ndarray
    child_slot: np.ndarray
    merge_reason: np.ndarray
    split_reason: np.ndarray
    retired: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray


def _merge(particles, ids, species, slots, reason, origin, spacing):
    env, group = np.nonzero(reason == OK)
    members = slots[env, group]
    source = env[:, None], members
    batch = Particles(*(field[source] for field in particles))._replace(particle_valid=members >= 0)
    first = (np.arange(len(env)), (members >= 0).argmax(axis=1))
    cell = np.floor((batch.particle_position[first] - origin) / spacing).astype(np.int64)
    reduced = mpm_material_coarsen(batch, ids[source], species[source], cell[:, None],
                                   batch.material[first][:, None], np.ones((len(env), 1), int), origin, spacing)
    survivors = reduced.particles.particle_valid
    success = (reduced.reason[:, 0] == 0) & (survivors.sum(axis=1) == 1)
    reason[env[~success], group[~success]] = INCOMPATIBLE
    keep = np.nonzero(survivors & success[:, None])
    return reduced, keep, members[keep]


def _split(particles, parents, count, fraction, offset, reason):
    env, group = np.nonzero(reason == OK)
    parent = env, parents[env, group]
    width = fraction.shape[-1]
    fields = [np.broadcast_to(field[parent][:, None], (len(env), width, *field.shape[2:])) for field in particles]
    valid = np.zeros((len(env), width), bool)
    valid[:, 0] = True
    batch = Particles(*fields)._replace(particle_valid=valid)
    refined = mpm_particle_refine(batch, np.zeros((len(env), 1), int), count[env, group, None],
                                  fraction[env, group, None], offset[env, group, None])
    reason[env[refined.unhandled], group[refined.unhandled]] = INVALID
    return refined.particles, env, group


def mpm_joint_resample(particles, particle_id, particle_fraction, next_id, merge_slot, parent_slot,
                       count, fraction, offset, *, grid_shape, origin=(0, 0, 0), spacing=1):
    """Merge explicit source sets, then allocate splits from the same old snapshot.

    merge_slot[env, group, member] uses -1 padding. A merge needs at least
    two compatible sources in one cell. All in-range claims of active groups
    participate in conflict detection, including duplicates within a group.
    Split requests follow mpm_particle_refine; zero count disables a group.
    The smallest-ID merge slot and child zero's parent slot are reused.
    Extra children take ascending free slots in request order, skipping whole
    groups that do not fit. All replacements get fresh IDs, merges first,
    then splits in request/child order. retired marks consumed OLD identities.
    """
    position, velocity, mass, volume, material, valid, gradient, affine, history = particles
    dtype = mass.dtype
    real = (position, velocity, volume, gradient, affine, history, particle_fraction, fraction, offset)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in real):
        raise TypeError('expected shared float32 or float64 precision')
    integers = (material, particle_id, next_id, merge_slot, parent_slot, count)
    if (valid.dtype != np.bool_ or any(field.dtype.kind != 'i' for field in integers)
            or next_id.dtype != particle_id.dtype):
        raise TypeError('expected bool mask, signed indices and matching signed ID types')
    shape = mass.shape
    if (mass.ndim != 2 or any(field.shape != shape for field in (valid, volume, material, particle_id))
            or position.shape != (*shape, 3) or velocity.shape != position.shape
            or gradient.shape != (*shape, 3, 3) or affine.shape != gradient.shape
            or history.shape[:2] != shape or particle_fraction.shape[:2] != shape or next_id.shape != shape[:1]
            or merge_slot.ndim != 3 or len(merge_slot) != len(mass) or count.ndim != 2 or len(count) != len(mass)
            or parent_slot.shape != count.shape or fraction.ndim != 3 or fraction.shape[:2] != count.shape
            or offset.shape != (*fraction.shape, 3)):
        raise ValueError('inconsistent particle or request axes')
    ids = np.sort(np.where(valid, particle_id, -1), axis=1)
    if (np.any(next_id < 0) or np.any(valid & ((particle_id < 0) | (particle_id >= next_id[:, None])))
            or np.any((ids[:, 1:] >= 0) & (ids[:, 1:] == ids[:, :-1]))):
        raise ValueError('live IDs must be unique and below next_id')
    origin, spacing = np.asarray(origin, dtype=dtype), np.asarray(spacing, dtype=dtype)
    if (origin.shape != (3,) or spacing.shape not in ((), (3,)) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('invalid grid geometry')
    usable = valid & (material >= 0) & (mass > 0) & (volume > 0)
    for field in (*real[:-2], mass):
        usable &= np.isfinite(field).all(axis=tuple(range(2, field.ndim)))
    usable &= ((particle_fraction >= 0) & (particle_fraction <= 1)).all(axis=tuple(range(2, particle_fraction.ndim)))
    claims = np.zeros(shape, int)
    active = merge_slot != -1
    enabled = count != 0
    sources = ((merge_slot, active), (parent_slot, enabled))
    for slots, mask in sources:
        index = np.nonzero(mask & (slots >= 0) & (slots < shape[1]))
        np.add.at(claims, (index[0], slots[index]), 1)

    def status(slots, mask):
        result = np.where(mask, INVALID, EMPTY)
        index = np.nonzero(mask & (slots >= 0) & (slots < shape[1]))
        old = index[0], slots[index]
        result[index] = np.where(claims[old] > 1, CONFLICT, np.where(usable[old], OK, INVALID))
        return result

    size = active.sum(axis=2)
    member = status(merge_slot, active)
    merge = np.select([size == 0, (member == CONFLICT).any(2), (size < 2) | (member == INVALID).any(2)],
                      [EMPTY, CONFLICT, INVALID], default=OK)
    split = status(parent_slot, enabled)
    split[enabled & ((count < 0) | (count > fraction.shape[2]))] = INVALID
    output = Particles(*(field.copy() for field in particles))
    new_id, species = particle_id.copy(), particle_fraction.copy()
    retired = np.zeros_like(valid)
    targets = np.full(merge.shape, -1, int)
    children = np.full(fraction.shape, -1, int)
    if (merge == OK).any():
        reduced, keep, slot = _merge(particles, particle_id, particle_fraction, merge_slot, merge, origin, spacing)
        accepted = merge == OK
        targets[accepted] = slot
        index = np.nonzero(active & accepted[..., None])
        retired[index[0], merge_slot[index]] = True
        for field in (*output, species):
            field[retired] = 0
        new_id[retired] = -1
        target = np.nonzero(accepted)[0], slot
        for field, values in zip((*output, species), (*reduced.particles, reduced.particle_fraction), strict=True):
            field[target] = values[keep]

    if (split == OK).any():
        refined, env, group = _split(particles, parent_slot, count, fraction, offset, split)
        free = ~output.particle_valid
        remaining = free.sum(axis=1)
        for request in range(count.shape[1]):
            need = count[:, request].astype(np.intp) - 1
            reason = split[:, request]
            reason[(reason == OK) & (need > remaining)] = FULL
            remaining -= np.where(reason == OK, need, 0)
        accepted = split == OK
        children[..., 0][accepted] = parent_slot[accepted]
        extra = accepted[..., None] & (np.arange(fraction.shape[2]) < count[..., None])
        extra[..., 0] = False
        chosen = free & (free.cumsum(1) <= extra.sum((1, 2))[:, None])
        children[extra] = np.nonzero(chosen)[1]
        row, child = np.nonzero(children[env, group] >= 0)
        request = env[row], group[row]
        parent = env[row], parent_slot[request]
        target = env[row], children[env[row], group[row], child]
        retired[parent] = True
        for field, values in zip(output, refined, strict=True):
            field[target] = values[row, child]
        species[target] = particle_fraction[parent]

    births = np.concatenate((targets, children.reshape(len(mass), count.shape[1] * fraction.shape[2])), axis=1)
    ranks = (births >= 0).cumsum(axis=1)
    total = (births >= 0).sum(axis=1)
    if np.any(total > np.iinfo(next_id.dtype).max - next_id):
        raise OverflowError('next_id exhausted')
    env, column = np.nonzero(births >= 0)
    new_id[env, births[env, column]] = next_id[env] + ranks[env, column] - 1
    grid = transfer(output.particle_position, output.particle_mass, output.particle_velocity,
                    output.particle_valid, origin, spacing, grid_shape)
    return Result(output, new_id, species, next_id + total.astype(next_id.dtype), targets, children,
                  merge, split, retired, *grid)


def run(*fields, grid_shape, origin=(0, 0, 0), spacing=1):
    """Flat BINDING adapter; grid nodes use z-fastest batch-state order."""
    result = mpm_joint_resample(Particles(*fields[:9]), *fields[9:], grid_shape=grid_shape,
                                origin=origin, spacing=spacing)
    batch = len(result.next_id)
    nodes = int(np.prod(grid_shape))
    return (*result.particles, *result[1:-2], result.grid_mass.reshape(batch, nodes),
            result.grid_momentum.reshape(batch, nodes, 3))
