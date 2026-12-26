"""SPH refinement with versioned identities and a buffered pressure stencil."""

from typing import NamedTuple

import numpy as np

from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache, sph_neighbor_cache
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure
from neuron_sim.sph.core.sph_split_merge.reference import APPLIED, INVALID, _integers, sph_split_merge


class TopologyCache(NamedTuple):
    neighbors: NeighborCache
    generation: np.ndarray


def sph_topology_transfer(pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                          particle_id, valid, next_id, request, request_valid, generation, request_generation,
                          support, skin, cache=None, *, split_count=2, eos='linear'):
    """Apply sph_split_merge requests, then evaluate pressure without advancing time.

    generation (E,N) versions each active ID. request_generation (E,R,2)
    must match the entry versions (ignore the split sentinel's version).
    All products get one plus the largest source version. Stale requests
    are INVALID and do not compete. Carry next_id, generation and cache forward.

    The first two material_params channels are reference density and stiffness.
    support and skin are scalar or (E,); smoothing_length controls refinement.
    pair indexes slots; pair_id and pair_generation tag candidates, padded -1.
    Only pair_valid contributes to pair_force (E,P,2,3) and force (E,N,3).
    """
    generation, versions, ids, request = map(_integers, (generation, request_generation, particle_id, request))
    valid = np.asarray(valid, bool)
    enabled = np.asarray(request_valid, bool)
    if generation.shape != valid.shape or ids.shape != valid.shape or valid.ndim != 2 or (generation[valid] < 0).any():
        raise ValueError('expected nonnegative active generation (E,N)')
    if (enabled.ndim != 2 or len(enabled) != len(valid) or request.shape != (*enabled.shape, 2)
            or versions.shape != request.shape):
        raise ValueError('expected request and request_generation (E,R,2)')
    stale = np.zeros_like(enabled)
    for env in range(len(valid)):
        current = dict(zip(ids[env, valid[env]], generation[env, valid[env]], strict=True))
        for slot in np.flatnonzero(enabled[env]):
            first, second = request[env, slot]
            left, right = versions[env, slot]
            stale[env, slot] = current.get(first) != left or (second != -1 and current.get(second) != right)

    state = sph_split_merge(pos, vel, mass, temperature, smoothing_length, material_id, material_params,
                            ids, valid, next_id, request, enabled & ~stale, split_count=split_count)
    state['status'][stale] = INVALID
    params = state['material_params']
    if params.shape[-1] < 2:
        raise ValueError('expected reference density and stiffness in material_params')
    active, new_ids = state['valid'], state['particle_id']
    generation[~active] = -1
    for env in np.flatnonzero(state['neighbors_dirty']):
        slots = {new_ids[env, slot]: slot for slot in np.flatnonzero(active[env])}
        cursor = int(next_id[env])
        applied = np.flatnonzero(state['status'][env] == APPLIED)
        for slot in sorted(applied, key=lambda index: request[env, index, 0]):
            first, second = request[env, slot]
            left, right = versions[env, slot]
            version = int(left if second == -1 else max(left, right)) + 1
            if version > np.iinfo(np.int64).max:
                raise ValueError('generation exhausted')
            if second == -1:
                generation[env, slots[first]] = version
                for child in range(split_count - 1):
                    generation[env, slots[cursor + child]] = version
                cursor += split_count - 1
            else:
                generation[env, slots[min(first, second)]] = version

    previous = None
    if cache is not None and cache.generation.shape == active.shape:
        previous = cache.neighbors
        cached_ids = np.where(cache.generation == generation, previous.particle_id, -1)
        previous = previous._replace(particle_id=cached_ids)
    pos, mass = state['pos'], state['mass']
    neighbors = sph_neighbor_cache(pos, mass, active, new_ids, support, skin, previous)
    table = neighbors.pop('cache')
    density, pair, mask = neighbors['density'], table.pair, neighbors['pair_valid']
    pressure = sph_pressure(density, params[..., 0], params[..., 1], active, eos=eos)
    env, slot = np.nonzero(mask)
    endpoints = pair[env, slot]
    index = env[:, None], endpoints
    delta = pos[env, endpoints[:, 0]] - pos[env, endpoints[:, 1]]
    radius = table.smoothing_length[env]
    squared = radius * radius
    scale = pos.dtype.type(315 / (64 * np.pi)) / (squared * radius)
    base = 1 - np.sum(delta * delta, axis=1) / squared
    gradient = ((-6 * scale / squared) * (base * base))[:, None] * delta
    pair_force = np.zeros((*pair.shape, 3), pos.dtype)
    pair_force[env, slot] = sph_pair_pressure_force(
        mass[index], density[index], pressure[index], gradient, active[index], mask[env, slot])
    force, count = sph_pair_force_gather(pair, pair_force[:, :, 0], mask, pos.shape[1])
    rows = np.arange(len(pos))[:, None, None]
    return dict(**state, **neighbors, generation=generation, cache=TopologyCache(table, generation.copy()),
                pair_id=np.where(pair >= 0, new_ids[rows, pair], -1),
                pair_generation=np.where(pair >= 0, generation[rows, pair], -1),
                pressure=pressure, pair_force=pair_force, force=force, count=count)
