"""Sparse cubic cells for three-dimensional SPH particle pairs."""

from itertools import product
from typing import NamedTuple

import numpy as np


class CellNeighbors(NamedTuple):
    cell: np.ndarray
    particle_id: np.ndarray
    pair: np.ndarray
    pair_valid: np.ndarray
    count: np.ndarray
    overflow: np.ndarray


def _nearby(cell, buckets, reach):
    """Enumerate the smaller of the stencil and the occupied grid."""
    if (2 * reach + 1) ** 3 > len(buckets):
        for other, ids in buckets.items():
            if all(abs(left - right) <= reach for left, right in zip(cell, other, strict=True)):
                yield from ids
    else:
        axes = [range(coord - reach, coord + reach + 1) for coord in cell]
        for other in product(*axes):
            yield from buckets.get(other, ())


def sph_cell_neighbors(pos, valid, origin, cell_size, support_radius, capacity):
    """Rebuild from pos (E,N,3), valid (E,N), shared origin (3,) and scalar sizes.

    cell (E,N,3) is floor((pos-origin)/cell_size), zero for disabled IDs.
    particle_id (E,N) packs valid IDs stably by (x,y,z) cell, padded with -1.
    A separation below R spans at most ceil(R/cell_size) cells on each axis.
    Test squared distances in position precision, excluding the support boundary.

    pair (E,capacity,2) stores the lexicographically first local (i,j), i < j,
    padded with -1; pair_valid marks the prefix. count (E,) is untruncated;
    overflow (E,) means count > capacity. Buckets have room for all N IDs.
    """
    pos = np.asarray(pos)
    valid = np.asarray(valid, dtype=bool)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    if valid.shape != pos.shape[:2] or not np.isfinite(pos[valid]).all():
        raise ValueError('expected valid (env, particle) and finite active positions')
    origin = np.asarray(origin, dtype=pos.dtype)
    width = np.asarray(cell_size, dtype=pos.dtype)
    radius = np.asarray(support_radius, dtype=pos.dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected a finite xyz origin')
    if any(value.ndim or not np.isfinite(value) or value <= 0 for value in (width, radius)):
        raise ValueError('cell_size and support_radius must be finite positive scalars')
    if not isinstance(capacity, (int, np.integer)) or isinstance(capacity, bool) or capacity < 0:
        raise ValueError('capacity must be a nonnegative integer')

    capacity = int(capacity)
    reach = int(np.ceil(float(radius) / float(width)))
    cell = np.zeros(pos.shape, dtype=np.int64)
    coords = np.floor((pos[valid].astype(np.float64) - origin) / width)
    if np.any((coords < -(2**63)) | (coords >= 2**63)):
        raise ValueError('cell coordinates must fit int64')
    cell[valid] = coords.astype(np.int64)
    particle_id = np.full(valid.shape, -1, dtype=np.int32)
    pair = np.full((len(pos), capacity, 2), -1, dtype=np.int32)
    count = np.zeros(len(pos), dtype=np.int64)
    for env, mask in enumerate(valid):
        buckets = {}
        active = np.flatnonzero(mask)
        for first in active:
            key = tuple(cell[env, first].tolist())
            buckets.setdefault(key, []).append(first)
        particle_id[env, :len(active)] = [idx for key in sorted(buckets) for idx in buckets[key]]
        for first in active:
            key = tuple(cell[env, first].tolist())
            candidates = sorted(idx for idx in _nearby(key, buckets, reach) if idx > first)
            if not candidates:
                continue
            delta = pos[env, candidates] - pos[env, first]
            inside = np.sum(delta * delta, axis=1) < radius * radius
            partners = np.asarray(candidates)[inside]
            start = count[env]
            count[env] += len(partners)
            if start < capacity:
                pair[env, start:count[env], 0] = first
                pair[env, start:count[env], 1] = partners[:capacity - start]
    return CellNeighbors(cell, particle_id, pair, pair[..., 0] >= 0, count, count > capacity)
