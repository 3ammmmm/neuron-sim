"""World-space coarsening and refinement between prescribed moving grids."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_frame_remesh.static import BINDING as BINDING
from neuron_sim.mpm.domain.mpm_material_coarsen import reference as coarsen
from neuron_sim.mpm.domain.mpm_moving_grid import reference as moving
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_particle_refine.reference import mpm_particle_refine


class Result(NamedTuple):
    particles: Particles
    world: Particles
    particle_id: np.ndarray
    particle_fraction: np.ndarray
    history_valid: np.ndarray
    target_slot: np.ndarray
    retired: np.ndarray
    child_slot: np.ndarray
    reason: np.ndarray
    committed: np.ndarray
    transfer: moving.Transfer


def _world(particles, frame):
    valid = particles.particle_valid
    mass = particles.particle_mass
    if any(field.dtype != mass.dtype for field in (particles.particle_position, particles.particle_velocity,
                                                   particles.affine)):
        raise TypeError('kinematic fields must share mass precision')
    origin, rotation, speed, spin = moving._frame(frame, len(valid), particles.particle_mass.dtype)
    arm = moving._apply(rotation, np.where(valid[..., None], particles.particle_position, 0))
    velocity = moving._apply(rotation, np.where(valid[..., None], particles.particle_velocity, 0))
    affine = rotation @ np.where(valid[..., None, None], particles.affine, 0) @ rotation.swapaxes(-1, -2)
    return particles._replace(
        particle_position=np.where(valid[..., None], origin + arm, particles.particle_position),
        particle_velocity=np.where(valid[..., None], speed + moving._apply(spin, arm) + velocity,
                                   particles.particle_velocity),
        affine=np.where(valid[..., None, None], spin + affine, particles.affine),
    )


def run(particles, particle_id, particle_fraction, history_valid, frame, current, cell, material, survivors,
        parent_id, count, fraction, offset, spacing, grid_shape, origin=(0, 0, 0)) -> Result:
    """Merge in world cells, then split surviving IDs at world offsets, then transfer at dt=0.

    Frame conventions and relative fields follow the moving-frame transfer. Material history and F
    are frame independent. Material-coarsening target_slot and retired describe old identities,
    even if particle refinement reuses a slot. First children retain IDs; extras are numbered
    above the input live maximum in request order. Invalid history may be copied
    but not merged. Any failed request or ID overflow aborts the environment:
    particles stay in the input frame, world is the original reconstruction,
    maps describe no change and the transfer is inactive. reason diagnoses the
    merge attempts, not commitment. Transfer outputs are not promoted to state.
    """
    valid = particles.particle_valid
    if history_valid.dtype != np.bool_ or history_valid.shape != valid.shape or (history_valid & ~valid).any():
        raise ValueError('expected history validity on live particle slots only')
    if parent_id.dtype.kind != 'i' or parent_id.shape != count.shape or count.ndim != 2 or len(count) != len(valid):
        raise ValueError('expected signed parent IDs on (env, request)')
    original = _world(particles, frame)
    merged = coarsen.mpm_material_coarsen(original, particle_id, particle_fraction, cell, material, survivors,
                                         origin, spacing)
    env, old = np.nonzero(merged.retired)
    target = env, merged.target_slot[env, old]
    conflict = ~history_valid[env, old] | ~history_valid[target]
    mass = particles.particle_mass
    failed = (merged.reason != coarsen.OK).any(axis=1)
    failed |= (valid & (~np.isfinite(mass) | (mass <= 0))).any(axis=1)
    failed[env[conflict]] = True

    matches = merged.particles.particle_valid[:, None] & (merged.particle_id[:, None] == parent_id[..., None])
    parent = np.where(matches, np.arange(valid.shape[1]), -1).max(axis=-1, initial=-1)
    split = mpm_particle_refine(merged.particles, parent, count, fraction, offset)
    slots = split.child_slot
    extra = slots[..., 1:] >= 0
    highest = np.where(valid, particle_id, -1).max(axis=1, initial=-1)
    overflow = highest > np.iinfo(particle_id.dtype).max - extra.sum(axis=(1, 2))
    committed = ~(failed | split.unhandled | overflow)
    rollback = ~committed
    slots[rollback] = -1
    ids = merged.particle_id
    species = merged.particle_fraction
    history = history_valid & ~merged.retired
    env, request, child = np.nonzero(slots >= 0)
    source = env, parent[env, request]
    destination = env, slots[env, request, child]
    history[destination] = history_valid[source]
    species[destination] = species[source]
    rows, requests, children = np.nonzero(slots[..., 1:] >= 0)
    rank = np.arange(len(rows)) - np.searchsorted(rows, rows) + 1
    ids[rows, slots[rows, requests, children + 1]] = highest[rows] + rank

    world = split.particles
    for output, before in zip((*world, ids, species, history),
                              (*original, particle_id, particle_fraction, history_valid), strict=True):
        output[rollback] = before[rollback]
    merged.retired[rollback] = False
    merged.target_slot[rollback] = np.where(valid[rollback], np.arange(valid.shape[1]), -1)
    active = world.particle_valid & committed[:, None]
    transfer = moving.run(world.particle_position, world.particle_mass, world.particle_velocity, world.affine,
                          active, current, current, spacing, grid_shape, 0)
    local = Particles(*(field.copy() for field in world))
    for output, relative, before in (
        (local.particle_position, transfer.local_position, particles.particle_position),
        (local.particle_velocity, transfer.relative_velocity, particles.particle_velocity),
        (local.affine, transfer.relative_affine, particles.affine),
    ):
        output[active] = relative[active]
        output[rollback] = before[rollback]
    return Result(local, world, ids, species, history, merged.target_slot, merged.retired, slots, merged.reason,
                  committed, transfer)
