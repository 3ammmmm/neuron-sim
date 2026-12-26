# Copyright 2023 DeepMind Technologies Limited
# Copyright 2016 Svetoslav Kolev
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_box.c (MuJoCo 4.1.0).
# Changes: batched exact signed gaps.
"""Sphere contacts with a closed convex polyhedron."""

import numpy as np

from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.primitives.vector_math import reference as _math

__all__ = ['BINDING', '_sphere_convex', 'candidates', 'run']


def _sphere_convex(sphere_pos, radius, convex_pos, convex_mat, hull):
    """Return world gap, midpoint and sphere-to-hull normal for a shared local Convex."""
    center = np.einsum('...ji,...j->...i', convex_mat, sphere_pos - convex_pos)
    support = np.einsum('...fi,fi->...f', center[..., None, :] - hull.vert[hull.face[:, 0]], hull.face_normal)
    best = np.argmax(support, axis=-1)
    height = np.max(support, axis=-1)
    outward = hull.face_normal[best]
    face = hull.vert[hull.face[best]]
    side = np.cross(np.roll(face, -1, axis=-2) - face, outward[..., None, :])
    on_face = np.all(np.sum((center[..., None, :] - face) * side, axis=-1) <= 0, axis=-1)

    starts, ends = hull.vert[hull.edge].swapaxes(0, 1)
    offset = _math.closest_segment_point(starts, ends, center[..., None, :]) - center[..., None, :]
    nearest = np.argmin(np.sum(offset * offset, axis=-1), axis=-1)
    delta = np.take_along_axis(offset, nearest[..., None, None], axis=-2)[..., 0, :]
    edge_normal, length = _math.normalize_with_norm(delta)
    use_plane = (height <= 0) | on_face
    normal = np.where(use_plane[..., None], -outward, edge_normal)
    gap = np.where(use_plane, height, length) - radius
    normal = np.einsum('...ij,...j->...i', convex_mat, normal)
    return gap, sphere_pos + (radius + gap * 0.5)[..., None] * normal, normal


def candidates(m, d):
    model = m.cast(d.dtype)
    table = tables(model)
    if table is None:
        return d
    family, pairs = table
    dist, pos, frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for slot, (sphere, convex, hull) in enumerate(pairs, family.slots.start):
        dist[:, slot], pos[:, slot], normal = _sphere_convex(
            d.geom_xpos[:, sphere], model.geom_size[sphere, 0], d.geom_xpos[:, convex], d.geom_xmat[:, convex], hull)
        frame[:, slot] = _math.make_frame(normal)
    return d.replace(cand_dist=dist, cand_pos=pos, cand_frame=frame)


def run(m, d):
    model = m.cast(d.dtype)
    result = candidates(model, d)
    if result is d:
        return d
    family, _ = tables(model)
    eligible = d.pair_hit.copy()
    eligible[:, family.pairs] = True
    return _contact_compact.compact(model, result.replace(pair_hit=eligible)).replace(pair_hit=d.pair_hit)
