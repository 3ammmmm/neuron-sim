# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: batched subgrids; window slots and filtering.
"""Assemble window-local prism contacts using the height-field sphere pair geometry and its face ties."""

import numpy as np

from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.core.contact_compact.reference import compact
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import _prism_contact
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.static import BINDING, tables
from neuron_sim.primitives.vector_math import reference as _math

__all__ = ['BINDING', 'candidates', 'run']
_MAXCONPAIR = 50


def _filter(valid, dist, pos):
    batch = np.flatnonzero(valid.sum(axis=1) > _MAXCONPAIR)
    if not len(batch):
        return
    active = valid[batch]
    points = pos[batch]
    best = np.argmin(np.where(active, dist[batch], np.inf), axis=1)
    nearest = np.full(active.shape, np.inf, dist.dtype)
    nearest[~active] = -1
    env = np.arange(len(batch))
    valid[batch] = False
    for _ in range(_MAXCONPAIR):
        valid[batch, best] = True
        nearest[env, best] = -1
        delta = points - points[env, best, None]
        np.minimum(nearest, np.sum(delta * delta, axis=2), out=nearest)
        best = np.argmax(nearest, axis=1)


def _window_contacts(hfield, origin, rotation, center, radius, margin, window):
    dtype = center.dtype
    size = hfield.hfield_size
    heights = hfield.hfield_data
    dims = np.asarray(heights.shape[::-1], dtype=dtype) - 1
    local = np.einsum('eji,ej->ei', rotation, center - origin)
    lower, upper = local - radius - margin, local + radius + margin
    first = np.maximum(0, np.floor((lower[:, :2] + size[:2]) / (2 * size[:2]) * dims))
    last = np.minimum(dims, np.ceil((upper[:, :2] + size[:2]) / (2 * size[:2]) * dims))
    line = first == last
    first -= line & (first > 0)
    last += line & (last < dims)
    overlap = np.all((lower[:, :2] <= size[:2]) & (upper[:, :2] >= -size[:2]), axis=1)
    overlap &= (upper[:, 2] >= -size[3]) & (lower[:, 2] <= size[2])

    rows, cols = window
    shape = (len(center), 2 * rows * cols)
    valid = np.zeros(shape, bool)
    dist = np.zeros(shape, dtype)
    pos = np.zeros((*shape, 3), dtype)
    frame = np.zeros((*shape, 3, 3), dtype)
    offsets = np.indices(window).reshape(2, -1)[::-1].T
    env, cell = np.nonzero(overlap[:, None] & np.all(offsets < (last - first)[:, None], axis=2))
    coords = first[env].astype(np.intp) + offsets[cell]
    keys = coords[:, 1] * (heights.shape[1] - 1) + coords[:, 0]
    order = np.argsort(keys, kind='stable')
    starts = np.flatnonzero(np.diff(keys[order])) + 1
    step = 2 * size[:2] / dims
    for group in np.split(order, starts) if len(order) else ():
        col, row = coords[group[0]]
        for tri in range(2):
            gc, gr = [col, col + tri, col + 1], [row + 1 - tri, row, row + 1]
            top = heights[gr, gc] * size[2]
            active = group[lower[env[group], 2] <= top.max()]
            if not len(active):
                continue
            batch, slot = env[active], 2 * cell[active] + tri
            verts = np.empty((6, 3), dtype)
            verts[:3, :2] = np.array([gc, gr], dtype=dtype).T * step - size[:2]
            verts[3:, :2] = verts[:3, :2]
            verts[:3, 2], verts[3:, 2] = -size[3], top
            gap, point, inward = _prism_contact(verts, local[batch], origin[batch], rotation[batch],
                                                center[batch], radius, margin)
            valid[batch, slot] = gap < margin
            dist[batch, slot], pos[batch, slot] = gap, point
            frame[batch, slot] = _math.make_frame(-inward)
    if shape[1] > _MAXCONPAIR:
        _filter(valid, dist, pos)
    env, slot = np.nonzero(valid)
    return env, slot, dist[env, slot], pos[env, slot], frame[env, slot]


def candidates(m, d):
    model = m.cast(d.dtype)
    table = tables(model)
    if table is None:
        return d
    family, intervals, rows = table
    hits = broadphase.run(model, d).pair_hit[:, family.pairs]
    sparse = []
    for pair, (hill, sphere, hfield, radius, margin, window) in enumerate(rows):
        batch = np.flatnonzero(hits[:, pair])
        env, slot, dist, pos, frame = _window_contacts(hfield, d.geom_xpos[batch, hill], d.geom_xmat[batch, hill],
                                                      d.geom_xpos[batch, sphere], radius, margin, window)
        sparse.append((batch[env], np.full_like(env, pair), slot, dist, pos, frame))
    fields = scatter(d.cand_dist, d.cand_pos, d.cand_frame, intervals,
                     *(np.concatenate(parts) for parts in zip(*sparse, strict=True)))
    return d.replace(**fields)


def run(m, d):
    model = m.cast(d.dtype)
    result = candidates(model, d)
    if result is d:
        return d
    family, _, _ = tables(model)
    eligible = d.pair_hit.copy()
    eligible[:, family.pairs] = True
    return compact(model, result.replace(pair_hit=eligible)).replace(pair_hit=d.pair_hit)
