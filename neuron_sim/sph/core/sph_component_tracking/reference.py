"""Connected SPH regions and one-to-one temporal identity matching."""

from typing import NamedTuple

import numpy as np


class ComponentHistory(NamedTuple):
    particle_id: np.ndarray
    mass: np.ndarray
    component_id: np.ndarray
    next_id: np.ndarray


def _regions(valid, edges, particle_id):
    parent = np.arange(len(valid))
    size = np.ones(len(valid), int)

    def root(slot):
        while parent[slot] != slot:
            parent[slot] = parent[parent[slot]]
            slot = parent[slot]
        return slot

    if np.any(edges < 0) or np.any(edges >= len(valid)):
        raise ValueError('active pair outside particle slots')
    for left, right in edges:
        if not (valid[left] and valid[right]):
            continue
        left, right = root(left), root(right)
        if left != right:
            if size[left] < size[right]:
                left, right = right, left
            parent[right] = left
            size[left] += size[right]

    slots = np.flatnonzero(valid)
    ids = particle_id[slots]
    if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
        raise ValueError('expected unique nonnegative particle IDs per environment')
    groups = {}
    for slot in slots[np.argsort(ids)]:
        groups.setdefault(root(slot), []).append(slot)
    return list(groups.values())


def _previous(history, env):
    if history is None:
        return {}, 0
    cursor = int(history.next_id[env])
    previous = {}
    for pid, mass, old in zip(history.particle_id[env], history.mass[env], history.component_id[env], strict=True):
        if pid == -1 and old == -1:
            continue
        if pid < 0 or pid in previous or not 0 <= old < cursor or not np.isfinite(mass) or mass <= 0:
            raise ValueError('invalid history or duplicate particle ID')
        previous[pid] = old, mass
    return previous, cursor


def sph_component_tracking(pos, vel, mass, surface_weight, particle_id, valid, pair, pair_valid, history=None):
    """Track undirected active pairs (E,P,2) masked by pair_valid (E,P).

    Particle fields are (E,N), except pos and vel (E,N,3). Sum supplied
    surface weights directly (a boolean surface mask counts particles).
    particle_region indexes the first count entries of each region table,
    ordered by minimum particle ID. Unused indices are -1, statistics zero.

    Pass the returned history to the next frame in the same environment order.
    Greedily match by descending sum of min(old mass, new mass) over shared
    particle IDs, then smaller old component ID, then smaller region index.
    Each side wins at most once. Unmatched children get fresh IDs in region
    order; unmatched ancestors retire permanently, even across empty frames.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    shape = pos.shape[:2]
    vel, mass, surface_weight = (np.asarray(field, pos.dtype) for field in (vel, mass, surface_weight))
    particle_id, pair = np.asarray(particle_id), np.asarray(pair)
    valid, pair_valid = np.asarray(valid, bool), np.asarray(pair_valid, bool)
    if not (vel.shape == pos.shape and mass.shape == surface_weight.shape == particle_id.shape == valid.shape == shape):
        raise ValueError('inconsistent particle shapes')
    if pair_valid.ndim != 2 or len(pair_valid) != len(pos) or pair.shape != (*pair_valid.shape, 2):
        raise ValueError('inconsistent pair shapes')
    if particle_id.dtype.kind != 'i' or pair.dtype.kind not in 'iu':
        raise ValueError('expected signed particle IDs and integer pairs')
    if (not all(np.isfinite(field[valid]).all() for field in (pos, vel, mass, surface_weight))
            or np.any(mass[valid] <= 0) or np.any(surface_weight[valid] < 0)):
        raise ValueError('expected finite state, positive mass and nonnegative surface weight')
    if history is not None and (history.next_id.shape != shape[:1] or history.mass.dtype != pos.dtype
                                or history.mass.ndim != 2 or len(history.mass) != len(pos)
                                or not history.mass.shape == history.particle_id.shape == history.component_id.shape
                                or any(field.dtype.kind != 'i' for field in
                                       (history.particle_id, history.component_id, history.next_id))
                                or np.any(history.next_id < 0)):
        raise ValueError('incompatible history')

    count = np.zeros(len(pos), np.int32)
    particle_region = np.full(shape, -1, np.int32)
    component_id = np.full(shape, -1, np.int64)
    total = np.zeros_like(mass)
    center = np.zeros_like(pos)
    momentum = np.zeros_like(pos)
    surface = np.zeros_like(mass)
    state = ComponentHistory(np.where(valid, particle_id, -1), np.where(valid, mass, 0),
                             component_id.copy(), np.zeros(len(pos), np.int64))
    for env in range(len(pos)):
        previous, cursor = _previous(history, env)
        groups = _regions(valid[env], pair[env, pair_valid[env]], particle_id[env])
        count[env] = len(groups)
        overlap = {}
        for region, slots in enumerate(groups):
            particle_region[env, slots] = region
            for slot in slots:
                weight = mass[env, slot]
                total[env, region] += weight
                center[env, region] += weight * pos[env, slot]
                momentum[env, region] += weight * vel[env, slot]
                surface[env, region] += surface_weight[env, slot]
                prior = previous.get(particle_id[env, slot])
                if prior is not None:
                    old, old_mass = prior
                    key = old, region
                    overlap[key] = overlap.get(key, pos.dtype.type(0)) + min(weight, old_mass)
            center[env, region] /= total[env, region]

        claimed = set()
        for _, old, region in sorted((-value, *key) for key, value in overlap.items()):
            if old not in claimed and component_id[env, region] == -1:
                component_id[env, region] = old
                claimed.add(old)
        for region, slots in enumerate(groups):
            if component_id[env, region] == -1:
                if cursor >= np.iinfo(np.int64).max:
                    raise OverflowError('component ID cursor exhausted')
                component_id[env, region] = cursor
                cursor += 1
            state.component_id[env, slots] = component_id[env, region]
        state.next_id[env] = cursor
    return dict(count=count, particle_region=particle_region, component_id=component_id,
                mass=total, center=center, momentum=momentum, surface_weight=surface, history=state)
