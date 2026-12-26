"""Buffered SPH cell lists with independent rebuilds per environment."""

from typing import NamedTuple

import numpy as np

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6


class NeighborCache(NamedTuple):
    pos: np.ndarray
    particle_id: np.ndarray
    valid: np.ndarray
    smoothing_length: np.ndarray
    skin: np.ndarray
    pair: np.ndarray


def sph_neighbor_cache(pos, mass, valid, particle_id, smoothing_length, skin, cache=None):
    """Return a new cache, rebuild bits, candidate slots and current pair_valid/density.

    Pass the previous result's cache unchanged. Integer IDs identify particles
    within each environment; pair endpoints are local slots, not IDs. Support h
    and padding skin are scalar or (E,). Build at h + skin and reuse while twice
    the largest displacement from the build frame stays within the padding.
    Changed membership, IDs, h or skin invalidate the corresponding row.
    pair (E,N*(N-1)//2,2) has -1 padding; pair_valid selects active candidates
    in place, not necessarily a prefix. Positive finite masses participate.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    nenv, size = pos.shape[:2]
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    particle_id = np.asarray(particle_id)
    if any(field.shape != pos.shape[:2] for field in (mass, valid, particle_id)) or particle_id.dtype.kind not in 'iu':
        raise ValueError('expected mass, valid and integer particle_id (env, particle)')
    active = valid & np.isfinite(mass) & (mass > 0)
    radius = np.broadcast_to(np.asarray(smoothing_length, dtype=pos.dtype), (nenv,))
    skin = np.broadcast_to(np.asarray(skin, dtype=pos.dtype), (nenv,))
    if (not np.isfinite(pos[active]).all() or not np.isfinite(radius + skin).all()
            or (radius <= 0).any() or (skin < 0).any()):
        raise ValueError('expected finite active positions, positive support and nonnegative skin')

    capacity = size * (size - 1) // 2
    if (cache is None or cache.pos.shape != pos.shape or cache.pos.dtype != pos.dtype
            or cache.particle_id.dtype != particle_id.dtype):
        rebuild = np.ones(nenv, bool)
        pair = np.empty((nenv, capacity, 2), np.int32)
        reference = pos.copy()
        ids = particle_id.copy()
    else:
        rebuild = (radius != cache.smoothing_length) | (skin != cache.skin)
        rebuild |= np.any((active != cache.valid) | (active & (particle_id != cache.particle_id)), axis=1)
        delta = np.zeros_like(pos)
        np.subtract(pos, cache.pos, out=delta, where=(active & ~rebuild[:, None])[..., None])
        maximum = np.max(np.linalg.norm(delta, axis=-1), axis=1, initial=0)
        rebuild |= 2 * maximum > skin
        reference = np.where(rebuild[:, None, None], pos, cache.pos)
        ids = np.where(rebuild[:, None], particle_id, cache.particle_id)
        pair = cache.pair.copy()

    density = np.zeros_like(mass)
    pair_valid = np.zeros(pair.shape[:2], bool)
    for env in range(nenv):
        row = slice(env, env + 1)
        if rebuild[env]:
            cutoff = radius[env] + skin[env]
            grid = sph_cell_neighbors(pos[row], active[row], np.zeros(3), cutoff, cutoff, capacity)
            pair[env] = grid.pair[0]
        slots = np.flatnonzero(pair[env, :, 0] >= 0)
        left, right = pair[env, slots].T
        delta = pos[env, left] - pos[env, right]
        inside = np.sum(delta * delta, axis=1) < radius[env] * radius[env]
        pair_valid[env, slots] = inside
        endpoints = pair[env, slots[inside]]
        rows = np.zeros(len(endpoints), int)
        density[row], _ = _poly6(pos[row], mass[row], active[row], radius[env], rows, endpoints)

    state = NeighborCache(reference, ids, active, radius.copy(), skin.copy(), pair)
    return dict(cache=state, rebuild=rebuild, pair=pair, candidate_valid=pair[..., 0] >= 0,
                pair_valid=pair_valid, density=density)
