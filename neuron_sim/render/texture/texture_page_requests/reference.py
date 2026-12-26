"""Per-environment texture streaming demand from visible camera samples."""

from typing import NamedTuple

import numpy as np


class TexturePageRequests(NamedTuple):
    pages: np.ndarray
    weights: np.ndarray
    count: np.ndarray
    overflow: np.ndarray
    overflow_count: np.ndarray


def texture_page_requests(pages, weights, visible, resident, capacity):
    """Rank missing (texid, level, tile_u, tile_v) pages independently per environment.

    For S=(env, camera, ...), pages is S+(4,), weights and visible are S,
    and resident is (env, slots, 4). Keys are signed integers; negative
    texid or level denotes an unused slot, but tile coordinates may be negative.
    Only visible positive finite weights contribute. Order by descending total,
    then ascending key. Pad to capacity with -1 keys and zero weights.
    count is the retained length; overflow_count counts omitted distinct pages.
    """
    shape = weights.shape
    if len(shape) < 2 or pages.shape != (*shape, 4) or visible.shape != shape:
        raise ValueError('expected matching camera samples and four-component page keys')
    nenv = shape[0]
    if resident.ndim != 3 or resident.shape[::2] != (nenv, 4):
        raise ValueError('expected resident pages (env, slots, 4)')
    if pages.dtype.kind != 'i' or resident.dtype.kind != 'i':
        raise TypeError('expected signed integer page keys')
    if visible.dtype != np.bool_ or weights.dtype not in (np.float32, np.float64):
        raise TypeError('expected boolean visibility and float32 or float64 weights')
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')

    requests = np.full((nenv, capacity, 4), -1, pages.dtype)
    totals = np.zeros((nenv, capacity), weights.dtype)
    count = np.zeros(nenv, np.int32)
    dropped = np.zeros(nenv, np.int32)
    active = visible & np.isfinite(weights) & (weights > 0) & (pages[..., :2] >= 0).all(axis=-1)
    for env in range(nenv):
        demand = pages[env][active[env]]
        if not len(demand):
            continue
        keys = np.concatenate((demand, resident[env]))
        values = np.zeros(len(keys), weights.dtype)
        values[:len(demand)] = weights[env][active[env]]
        texid, level, tile_u, tile_v = keys.T
        order = np.lexsort((values, tile_v, tile_u, level, texid))
        keys, values = keys[order], values[order]
        starts = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)])
        missing = values[starts] > 0
        unique = keys[starts[missing]]
        sums = np.add.reduceat(values, starts)[missing]
        selected = np.argsort(-sums, kind='stable')[:capacity]
        count[env] = len(selected)
        dropped[env] = len(unique) - len(selected)
        requests[env, :len(selected)] = unique[selected]
        totals[env, :len(selected)] = sums[selected]
    return TexturePageRequests(requests, totals, count, dropped > 0, dropped)
