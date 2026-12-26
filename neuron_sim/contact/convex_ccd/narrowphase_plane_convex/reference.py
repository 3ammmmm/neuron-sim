# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0).
# Changes: batched C support masks.
"""Plane contacts for boxes and convex mesh assets."""

import numpy as np

from neuron_sim.contact.convex_ccd.narrowphase_plane_convex.static import BINDING, BOX_CORNER_ORDER, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.convex_ccd.convex import reference as _convex
from neuron_sim.primitives.vector_math import reference as _math

__all__ = ['BINDING', 'candidates', 'run']


def _mesh_mask(mesh, height, normal):
    degrees, normals, quads, graph, bisectors = mesh
    if graph is None:
        anchor = height.argmin(axis=-1)
    else:
        ids, neighbors, extrema = graph
        cell = (normal < -.4).astype(int) - (normal > .4) + 1
        index = extrema[cell[..., 0] * 9 + cell[..., 1] * 3 + cell[..., 2]]
        while True:
            ring = neighbors[index]
            scores = np.take_along_axis(height, ids[ring], axis=-1)
            best = np.take_along_axis(ring, scores.argmin(axis=-1, keepdims=True), axis=-1)[..., 0]
            if np.array_equal(best, index):
                break
            index = best
        anchor = ids[index]
    alignment = np.sum(normals[anchor] * normal[..., None, :], axis=-1)
    face = np.where(np.arange(normals.shape[1]) < degrees[anchor, None], alignment, np.inf).argmin(axis=-1)
    for vertex, first, second, axis in bisectors:
        tied = (anchor == vertex) & ((face == first) | (face == second))
        face = np.where(tied, np.where(np.sum(normal * axis, axis=-1) < 0, second, first), face)
    mask = np.zeros_like(height, dtype=bool)
    np.put_along_axis(mask, quads[anchor, face], True, axis=-1)
    mask &= height <= 0
    np.put_along_axis(mask, anchor[..., None], True, axis=-1)
    return mask


def _points(vertices, mesh, normal, rotation, center, origin, bound, duplicate):
    local = np.vecmat(normal, rotation)
    height = np.sum(vertices * local[..., None, :], axis=-1)
    distance = height + np.sum((center - origin) * normal, axis=-1, keepdims=True)
    allowed = height <= 0 if mesh is None else _mesh_mask(mesh, height, local)
    mask = allowed & (distance <= bound)
    if mesh is None:
        mask[..., BOX_CORNER_ORDER] &= np.cumsum(mask[..., BOX_CORNER_ORDER], axis=-1) <= 4
    mask |= ~mask.any(axis=-1, keepdims=True) & (np.arange(len(vertices)) == height.argmin(axis=-1, keepdims=True))
    indices = _convex.manifold_points(vertices, mask, local)
    unique = ~np.tril(indices[..., :, None] == indices[..., None, :], -1).any(axis=-1)
    missing = unique.sum(axis=-1) != mask.sum(axis=-1)
    if np.any(missing):
        ordered = np.argsort(~mask, axis=-1, kind='stable')[..., :4]
        valid = np.take_along_axis(mask, ordered, axis=-1)
        indices = np.where(missing[..., None], np.where(valid, ordered, ordered[..., :1]), indices)
        unique = np.where(missing[..., None], valid, unique)
    vertex_dist = np.take_along_axis(distance, indices, axis=-1)
    pos = center[..., None, :] + np.matvec(rotation[..., None, :, :], vertices[indices])
    pos -= .5 * vertex_dist[..., None] * normal[..., None, :]
    return np.where(unique, vertex_dist, duplicate), pos, _math.make_frame(normal)[..., None, :, :]


def candidates(m, d):
    groups = tables(m.cast(d.dtype))
    if not groups:
        return d
    dist, pos, frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for plane, solid, slots, vertices, mesh, bound, duplicate in groups:
        dist[:, slots], pos[:, slots], frame[:, slots] = _points(
            vertices, mesh, d.geom_xmat[..., 2][:, plane], d.geom_xmat[:, solid],
            d.geom_xpos[:, solid], d.geom_xpos[:, plane], bound, duplicate)
    return d.replace(cand_dist=dist, cand_pos=pos, cand_frame=frame)


def run(m, d):
    result = candidates(m, d)
    return d if result is d else _contact_compact.compact(m.cast(d.dtype), result)
