# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, batched masked SAT.
"""Separating-axis queries on convex hulls expressed in a common frame."""

import numpy as np

from neuron_sim.contact.convex_ccd.convex_sat.static import EDGE_NORM2_MIN, FACE_COS_LIMIT, INVALID_OVERLAP


def _dot(left, right):
    return np.einsum('...i,...i->...', left, right)


def _rsqrt32(value):
    return np.reciprocal(np.sqrt(value))


def _unit(vector):
    """SAT float32: ordered sum of squares, length via rsqrt, shared reciprocal.

    Match the Context's rsqrt_exact and recip_exact operations (NumPy
    float32 reference). Each ufunc rounds separately. A zero squared length
    uses divisor one; unlike emit_normalize3 there is no small-vector axis.
    Padding is excluded by the caller's candidate masks, not by its magnitude.
    """
    if vector.dtype == np.float32:
        squared = vector * vector
        total = (squared[..., 0:1] + squared[..., 1:2]) + squared[..., 2:3]
        safe = np.where(total == 0, np.float32(1), total)
        inv_root = _rsqrt32(safe)
        length = safe * np.where(np.isinf(safe), np.float32(1), inv_root)
        return vector * np.reciprocal(length)
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.where(length == 0, 1, length)


def _join_axes(*groups):
    batch = np.broadcast_shapes(*(group.shape[:-2] for group in groups))
    return np.concatenate([np.broadcast_to(group, batch + group.shape[-2:]) for group in groups], axis=-2)


def _row(rows, index):
    rows = np.broadcast_to(rows, index.shape + rows.shape[-2:])
    return np.take_along_axis(rows, index[..., None, None], axis=-2)[..., 0, :]


def _project(axes, vertices):
    return np.einsum('...fc,...vc->...fv', axes, vertices)


def _winner(cost):
    """Ordered minimum with a relative tie band; +inf denotes a masked slot."""
    factor = cost.dtype.type(1 - 16 * np.finfo(cost.dtype).eps)
    best = cost[..., 0]
    index = np.zeros(best.shape, dtype=np.intp)
    for slot in range(1, cost.shape[-1]):
        candidate = cost[..., slot]
        better = (candidate < best * factor) & (candidate * factor < best)
        best = np.where(better, candidate, best)
        index = np.where(better, slot, index)
    return index


def sat_box_box(vertices_a, vertices_b, normals_a, normals_b, edge_dir_a, edge_dir_b):
    """Return raw unit axis, orientation sign and edge-contact flag (batch axes first)."""
    return _box_query(vertices_a, vertices_b, normals_a, normals_b, edge_dir_a, edge_dir_b)[:3]


def _box_query(vertices_a, vertices_b, normals_a, normals_b, edge_dir_a, edge_dir_b):
    cross = np.cross(edge_dir_a[..., None, :, :], edge_dir_b[..., :, None, :])
    cross = cross.reshape(cross.shape[:-3] + (-1, 3))
    axes = _join_axes(normals_a, normals_b, _unit(cross))
    proj_a, proj_b = _project(axes, vertices_a), _project(axes, vertices_b)
    forward = proj_a.max(axis=-1) - proj_b.min(axis=-1)
    reverse = proj_b.max(axis=-1) - proj_a.min(axis=-1)
    overlap = np.minimum(forward, reverse)
    nface = normals_a.shape[-2] + normals_b.shape[-2]
    overlap[..., nface:] = np.where(_dot(cross, cross) < EDGE_NORM2_MIN, INVALID_OVERLAP, overlap[..., nface:])
    best = _winner(overlap)
    axis = _row(axes, best)
    face_axis = _row(axes, _winner(overlap[..., :nface]))
    signs = np.where(forward > reverse, -1, 1)
    sign = np.take_along_axis(signs, best[..., None], axis=-1)[..., 0]
    edge = (best >= nface) & (np.abs(_dot(axis, face_axis)) < FACE_COS_LIMIT)
    return axis, sign, edge, best, np.take_along_axis(overlap, best[..., None], axis=-1)[..., 0]


def _arcs_intersect(first, second, third, fourth):
    ba, dc = np.cross(second, first), np.cross(fourth, third)
    cba, dba = _dot(third, ba), _dot(fourth, ba)
    adc, bdc = _dot(first, dc), _dot(second, dc)
    return (cba * dba < 0) & (adc * bdc < 0) & (cba * bdc > 0)


def sat_gaussmap(centroid_a, faces_a, faces_b, vertices_a, vertices_b, normals_a, normals_b,
                 edges_a, edges_b, edge_face_normals_a, edge_face_normals_b,
                 vert_mask_a=True, vert_mask_b=True, face_mask_a=True, face_mask_b=True,
                 edge_mask_a=True, edge_mask_b=True):
    """Return face axis, overlap, edge indices (...,2) in A/B, edge distance, edge axis, face-separated.

    Edges contain endpoints (..., E, 2, 3); their incident normals have the same shape.
    Face polygons are only needed by downstream clipping. Masks are True for real slots.
    A positive edge distance also indicates separation. With no eligible pair the distance
    is -inf and its indices and axis are not meaningful.
    """
    axes = _join_axes(normals_a, -normals_b)
    proj_a, proj_b = _project(axes, vertices_a), _project(axes, vertices_b)
    max_a = np.where(np.atleast_1d(vert_mask_a)[..., None, :], proj_a, -np.inf).max(axis=-1)
    min_b = np.where(np.atleast_1d(vert_mask_b)[..., None, :], proj_b, np.inf).min(axis=-1)
    dist = max_a - min_b
    valid = _join_axes(np.broadcast_arrays(face_mask_a, normals_a[..., 0])[0][..., None],
                       np.broadcast_arrays(face_mask_b, normals_b[..., 0])[0][..., None])[..., 0]
    separated = ((dist < 0) & valid).any(axis=-1)
    overlap = np.where(valid, np.where(dist < 0, INVALID_OVERLAP, dist), np.inf)
    face_idx = _winner(overlap)
    face_dist = np.take_along_axis(overlap, face_idx[..., None], axis=-1)[..., 0]

    start_a = edges_a[..., None, :, 0, :]
    start_b = edges_b[..., :, None, 0, :]
    dir_a = _unit(start_a - edges_a[..., None, :, 1, :])
    dir_b = _unit(start_b - edges_b[..., :, None, 1, :])
    cross = np.cross(dir_a, dir_b)
    axis = _unit(cross)
    outward = _dot(axis, start_a - centroid_a[..., None, None, :]) > 0
    axis = np.where(outward[..., None], axis, -axis)
    minkowski = _arcs_intersect(edge_face_normals_a[..., None, :, 0, :], edge_face_normals_a[..., None, :, 1, :],
                                -edge_face_normals_b[..., :, None, 0, :], -edge_face_normals_b[..., :, None, 1, :])
    edge_ok = minkowski & (_dot(cross, cross) >= EDGE_NORM2_MIN) & edge_mask_a
    edge_ok = edge_ok & np.atleast_1d(edge_mask_b)[..., :, None]
    distance = np.where(edge_ok, _dot(axis, start_b - start_a), -np.inf)
    batch = np.broadcast_shapes(face_idx.shape, distance.shape[:-2])
    distance = np.broadcast_to(distance, batch + distance.shape[-2:]).reshape(batch + (-1,))
    best = _winner(-distance)
    count_a = edges_a.shape[-3]
    pair = np.stack((best % count_a, best // count_a), axis=-1)
    axes_flat = axis.reshape(axis.shape[:-3] + (-1, 3))
    face_idx = np.broadcast_to(face_idx, batch)
    return (_row(axes, face_idx), np.broadcast_to(face_dist, batch), pair,
            np.take_along_axis(distance, best[..., None], -1)[..., 0], _row(axes_flat, best),
            np.broadcast_to(separated, batch))
