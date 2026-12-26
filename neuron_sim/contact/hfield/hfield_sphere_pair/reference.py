# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: batched prism CCD ties; masked subgrid; batched row-major loop.
"""One height field against one sphere; no global slots or contact reduction."""

from typing import NamedTuple

import numpy as np

from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.reference import _sphere_convex
from neuron_sim.contact.core.mesh import HField, _hull
from neuron_sim.contact.narrowphase.native_cylinder_pair.reference import _epa, _gjk
from neuron_sim.primitives.vector_math import reference as _math


class PrismContacts(NamedTuple):
    prism_id: np.ndarray
    valid: np.ndarray
    dist: np.ndarray
    pos: np.ndarray
    frame: np.ndarray


_FACES = ((3, 4, 5), (2, 1, 0), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))


def _prism_ccd(verts, origin, rotation, center, radius, margin):
    """Supply world-space prism and sphere witnesses to the ordered native CCD traversal."""
    world = (rotation[:, None] * verts[:, None, :]).sum(axis=-1) + origin[:, None]
    rows = np.arange(len(center))

    def support(direction):
        local = (rotation * direction[:, :, None]).sum(axis=1)
        start = 3 * (local[:, 2] >= 0)
        face = verts[start[:, None] + np.arange(3)]
        index = start + (face * local[:, None]).sum(axis=-1).argmax(axis=1)
        offset = (.5 * margin) * direction
        first = world[rows, index] + offset
        second = center - radius * direction - offset
        return np.column_stack((first - second, first, second, index, np.zeros_like(index)))

    centroid = verts.sum(axis=0) * (1. / 6.)
    delta = (rotation * centroid).sum(axis=-1) + origin - center
    simplex, count, enclosed = _gjk(support, delta, 1e-6, 35)
    hit, first, second, depth, _ = _epa(support, simplex, count, enclosed, 1e-6, 35)
    return hit, first, second, depth


def _prism_contact(verts, local, origin, rotation, center, radius, margin):
    """Resolve double-precision face ties, including roundoff from the world transform."""
    hull = _hull(verts, _FACES)
    gap, point, inward = _sphere_convex(center, radius, origin, rotation, hull)
    if center.dtype == np.float64:
        heights = np.einsum('efi,fi->ef', local[:, None] - verts[hull.face[:, 0]], hull.face_normal)
        nearest = heights.max(axis=1, keepdims=True)
        roundoff = 16 * np.finfo(center.dtype).eps * np.max(abs(verts))
        tied = (nearest[:, 0] <= 0) & ((nearest - heights <= roundoff).sum(axis=1) > 1)
        if tied.any():
            hit, first, second, depth = _prism_ccd(verts, origin[tied], rotation[tied], center[tied], radius, margin)
            selected = np.flatnonzero(tied)[hit]
            inward[selected] = _math.normalize(second[hit] - first[hit])
            gap[selected], point[selected] = margin - depth[hit], .5 * (first[hit] + second[hit])
    return gap, point, inward


def hfield_sphere_pair(hfield: HField, hfield_pos, hfield_mat, sphere_pos, radius, margin=0):
    """Return fixed (env, prism, ...) records in C order, with world-space frames.

    Pose arrays have a leading environment axis. Radius and detection margin
    are shared scalars. The shared prism_id is 2 * (row * cols + col) + tri,
    where cols counts cells and tri is 0 (upper left) or 1 (lower right).
    Only valid records count.
    """
    dtype = sphere_pos.dtype
    size = np.asarray(hfield.hfield_size, dtype=dtype)
    heights = np.asarray(hfield.hfield_data, dtype=dtype) * size[2]
    rows, cols = (length - 1 for length in heights.shape)
    radius, margin = np.asarray(radius, dtype=dtype), np.asarray(margin, dtype=dtype)
    local = np.einsum('eji,ej->ei', hfield_mat, sphere_pos - hfield_pos)
    lower, upper = local - (radius + margin), local + (radius + margin)
    count = 2 * rows * cols
    shape = (len(local), count)
    valid = np.zeros(shape, bool)
    dist = np.zeros(shape, dtype)
    pos = np.zeros((*shape, 3), dtype)
    frame = np.zeros((*shape, 3, 3), dtype)

    dims = np.array([cols, rows], dtype=dtype)
    step = 2 * size[:2] / dims
    first = np.maximum(0, np.floor((lower[:, :2] + size[:2]) / (2 * size[:2]) * dims))
    last = np.minimum(dims, np.ceil((upper[:, :2] + size[:2]) / (2 * size[:2]) * dims))
    line = first == last
    first -= line & (first > 0)
    last += line & (last < dims)
    overlap = np.all((lower[:, :2] <= size[:2]) & (upper[:, :2] >= -size[:2]), axis=1)
    overlap &= (upper[:, 2] >= -size[3]) & (lower[:, 2] <= size[2])

    for row in range(int(first[overlap, 1].min(initial=rows)), int(last[overlap, 1].max(initial=0))):
        row_hit = overlap & (first[:, 1] <= row) & (row < last[:, 1])
        if not np.any(row_hit):
            continue
        for col in range(int(first[row_hit, 0].min()), int(last[row_hit, 0].max())):
            cell = row_hit & (first[:, 0] <= col) & (col < last[:, 0])
            if not np.any(cell):
                continue
            for tri in range(2):
                slot = 2 * (row * cols + col) + tri
                gc, gr = [col, col + tri, col + 1], [row + 1 - tri, row, row + 1]
                top = heights[gr, gc]
                active = cell & (lower[:, 2] <= top.max())
                if not np.any(active):
                    continue
                verts = np.empty((6, 3), dtype)
                verts[:3, :2] = np.array([gc, gr], dtype=dtype).T * step - size[:2]
                verts[3:, :2] = verts[:3, :2]
                verts[:3, 2], verts[3:, 2] = -size[3], top
                gap, point, inward = _prism_contact(verts, local[active], hfield_pos[active], hfield_mat[active],
                                                    sphere_pos[active], radius, margin)
                valid[active, slot] = gap < margin
                dist[active, slot], pos[active, slot] = gap, point
                frame[active, slot] = _math.make_frame(-inward)

    return PrismContacts(np.arange(count, dtype=np.int32), valid, dist, pos, frame)
