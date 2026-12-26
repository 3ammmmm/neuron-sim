# Copyright 2026 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_nonconvex.c (MuJoCo 4.1.0).
# Changes: batched subgrids.
"""Map capsule prism records to window-local contact candidates."""

import numpy as np

from neuron_sim.contact.core.contact_compact.reference import compact
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_local_record
from neuron_sim.contact.hfield.narrowphase_hfield_capsule.static import BINDING, tables
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.reference import _filter

__all__ = ['BINDING', 'candidates', 'run']


def _window_contacts(data, opt, hill, capsule, hfield, size, margin, window):
    origin, rotation = data.geom_xpos[:, hill], data.geom_xmat[:, hill]
    center, matrix = data.geom_xpos[:, capsule], data.geom_xmat[:, capsule]
    local = np.vecmat(center - origin, rotation)
    extent = abs(np.vecmat(matrix[..., 2], rotation)) * size[1] + size[0] + margin
    lower, upper = local - extent, local + extent
    half = hfield.hfield_size[:2]
    dims = np.asarray(hfield.hfield_data.shape[::-1], dtype=data.dtype) - 1
    first = np.maximum(0, np.floor((lower[:, :2] + half) / (2 * half) * dims))
    last = np.minimum(dims, np.ceil((upper[:, :2] + half) / (2 * half) * dims))
    line = first == last
    first -= line & (first > 0)
    last += line & (last < dims)
    overlap = (lower[:, 2] <= hfield.hfield_size[2]) & (upper[:, 2] >= -hfield.hfield_size[3])
    offsets = np.indices(window).reshape(2, -1)[::-1].T
    env, cell = np.nonzero(overlap[:, None] & np.all(offsets < (last - first)[:, None], axis=2))
    col, row = (first[env].astype(np.intp) + offsets[cell]).T
    keys = row * (hfield.hfield_data.shape[1] - 1) + col
    order = np.argsort(keys, kind='stable')
    starts = np.flatnonzero(np.diff(keys[order])) + 1
    shape = (data.nenv, 2 * len(offsets))
    valid = np.zeros(shape, bool)
    dist = np.zeros(shape, data.dtype)
    pos = np.zeros((*shape, 3), data.dtype)
    frame = np.zeros((*shape, 3, 3), data.dtype)
    for group in np.split(order, starts) if len(order) else ():
        batch = env[group]
        for tri in range(2):
            prism = 2 * keys[group[0]] + tri
            record = hfield_capsule_local_record(hfield, origin[batch], rotation[batch], center[batch], matrix[batch],
                                                 size, (hill, capsule), prism, margin, opt.ccd_iterations,
                                                 opt.ccd_tolerance)
            slot = 2 * cell[group] + tri
            valid[batch, slot] = record.valid
            dist[batch, slot], pos[batch, slot], frame[batch, slot] = record.dist, record.pos, record.frame
    _filter(valid, dist, pos)
    env, slot = np.nonzero(valid)
    return env, slot, dist[env, slot], pos[env, slot], frame[env, slot]


def candidates(m, d):
    table = tables(m.cast(d.dtype))
    if table is None:
        return d
    required, intervals, rows = table
    for field in ('cand_dist', 'cand_pos', 'cand_frame'):
        available = getattr(d, field).shape[1]
        if available != required:
            name = m.names.tobytes().partition(b'\0')[0].decode()
            raise ValueError(f'{name}: {field}: expected {required} candidate slots, got {available}')
    sparse = []
    for pair, row in enumerate(rows):
        env, slot, dist, pos, frame = _window_contacts(d, m.opt, *row)
        sparse.append((env, np.full_like(env, pair), slot, dist, pos, frame))
    fields = scatter(d.cand_dist, d.cand_pos, d.cand_frame, intervals,
                     *(np.concatenate(parts) for parts in zip(*sparse, strict=True)))
    return d.replace(**fields)


def run(m, d):
    model = m.cast(d.dtype)
    result = candidates(model, d)
    return d if result is d else compact(model, result)
