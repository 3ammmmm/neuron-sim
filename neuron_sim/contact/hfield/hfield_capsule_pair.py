# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c, src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: batched prism contacts; batched simplex operations; retain prism indices.
"""Pair-local heightfield contacts, in row/column/triangle order."""

from itertools import combinations
from operator import index
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="hfield_capsule_pair",
    summary="Pair-local contact records between a height field and a capsule, one per prism.",
    reference=("Contacts", "hfield_capsule_local_record", "hfield_capsule_pair"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


class Contacts(NamedTuple):
    valid: np.ndarray
    geom: np.ndarray
    dist: np.ndarray
    pos: np.ndarray
    frame: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _divide(num, den):
    return num / np.where(den != 0, den, 1)


def _simplex(points):
    """Project onto the simplex using C's signed-volume face traversal."""
    batch, size = points.shape[:2]
    row = np.arange(batch)
    first = points[:, 0]
    if size == 1:
        return np.ones((batch, 1), dtype=points.dtype), first
    second = points[:, 1]
    edge = second - first
    if size == 2:
        denom = _dot(edge, edge)
        projected = second - _divide(_dot(second, edge), denom)[:, None] * edge
        dim = 2 - abs(edge[:, ::-1]).argmax(axis=1)
        det = -edge[row, dim]
        minors = np.stack((projected[row, dim] - second[row, dim], first[row, dim] - projected[row, dim]), axis=1)
        inside = (np.sign(minors) == np.sign(det[:, None])) & (minors != 0)
        on_edge = inside.all(axis=1) & (denom >= 1e-30)
        use_first = inside[:, 0] & (denom >= 1e-30)
        endpoints = np.stack((use_first, ~use_first), axis=1)
        weights = np.where(on_edge[:, None], _divide(minors, det[:, None]), endpoints)
        return weights, np.where(on_edge[:, None], projected, np.where(use_first[:, None], first, second))
    elif size == 3:
        third = points[:, 2]
        diagonal, last = third - first, third - second
        normal = np.cross(edge, diagonal)
        dim = abs(normal).argmax(axis=1)
        det = normal[row, dim]
        candidate = np.cross(last, edge)
        plane, denom = _dot(candidate, second), _dot(candidate, candidate)
        for alternative, origin in ((normal, first), (np.cross(diagonal, last), third)):
            retry = (denom != 0) & ((plane == 0) | (denom <= 1e-15))
            candidate = np.where(retry[:, None], alternative, candidate)
            plane = np.where(retry, _dot(alternative, origin), plane)
            denom = np.where(retry, _dot(alternative, alternative), denom)
        projected = candidate * _divide(plane, denom)[:, None]
        shifted = points - projected[:, None]
        minors = np.stack([np.cross(shifted[:, left], shifted[:, right])[row, dim]
                           for left, right in ((1, 2), (2, 0), (0, 1))], axis=1)
    else:
        minors = np.stack([sign * _dot(points[:, left], np.cross(points[:, mid], points[:, right]))
                           for (left, mid, right), sign in zip(reversed(list(combinations(range(4), 3))),
                                                              (-1, 1, -1, 1), strict=True)], axis=1)
        det = minors.sum(axis=1)
        projected = np.zeros_like(first)
    inside = (np.sign(minors) == np.sign(det[:, None])) & (minors != 0)
    weights = _divide(minors, minors.sum(axis=1)[:, None])
    best = np.full(batch, np.inf, dtype=points.dtype)
    for opposite in range(size):
        outside = ~inside[:, opposite]
        if not outside.any():
            continue
        face = np.arange(size) != opposite
        vertices = points[outside][:, face]
        bary, projection = _simplex(vertices)
        linear = (bary[..., None] * vertices).sum(axis=1)
        norm = _dot(linear, linear)
        better = norm < best[outside]
        use = row[outside][better]
        best[use] = norm[better]
        weights[use] = 0
        weights[np.ix_(use, face)] = bary[better]
        projected[use] = projection[better]
    return weights, projected


def _closest(points, count):
    weights = np.zeros(points.shape[:2], dtype=points.dtype)
    projected = np.zeros_like(points[:, 0])
    for size in range(1, 5):
        use = count == size
        if use.any():
            weights[use, :size], projected[use] = _simplex(points[use, :size])
    return weights, projected


def _support(prism, origin, rotation, center, axis, direction, radius, margin):
    row = np.arange(len(center))
    direction = _math.normalize(direction)
    local_dir = np.vecmat(direction, rotation)
    top = (local_dir[:, 2] >= 0) * 3
    face = prism[row[:, None], top[:, None] + np.arange(3)]
    point = origin + np.matvec(rotation, prism[row, top + _dot(face, local_dir[:, None]).argmax(axis=1)])
    end = center + np.where((_dot(axis, direction) <= 0)[:, None], axis, -axis)
    return np.stack((point + .5 * margin * direction, end - (radius + .5 * margin) * direction), axis=1)


def _gjk(prism, origin, rotation, center, axis, radius, margin, iterations, tolerance):
    row = np.arange(len(center))
    simplex = np.zeros((len(row), 4, 2, 3), dtype=center.dtype)
    count = np.zeros(len(row), dtype=int)
    active = np.ones(len(row), dtype=bool)
    direction = origin + np.matvec(rotation, prism.mean(axis=1)) - center
    direction[np.linalg.norm(direction, axis=-1) < 1e-15] = (1, 0, 0)
    witness = np.zeros_like(simplex[:, 0])
    discrete = radius == 0 and margin == 0
    epsilon = 0 if discrete else .5 * tolerance**2
    for _ in range(iterations):
        pair = _support(prism, origin, rotation, center, axis, -direction, radius, margin)
        diff = pair[:, 0] - pair[:, 1]
        active &= (count == 0) | (_dot(direction, direction - diff) >= epsilon)
        if discrete:
            repeated = (simplex == pair[:, None]).all(axis=(-1, -2))
            active &= ~(repeated & (np.arange(4) < count[:, None])).any(axis=1)
        if not active.any():
            break
        simplex[row[active], count[active]] = pair[active]
        count[active] += 1
        bary, projected = _closest(simplex[:, :, 0] - simplex[:, :, 1], count)
        anchor = simplex[row, bary.argmax(axis=1)]
        witness[active] = (anchor + (bary[..., None, None] * (simplex - anchor[:, None])).sum(axis=1))[active]
        order = np.argsort(bary == 0, axis=1, stable=True)
        simplex[active] = simplex[row[:, None], order][active]
        count[active] = (bary > 0).sum(axis=1)[active]
        norm = np.linalg.norm(projected, axis=-1)
        active &= (count < 4) & (norm > 1e-15) & (abs(norm - np.linalg.norm(direction, axis=-1)) >= 1e-15)
        direction = projected
    return witness, simplex, count


def _epa(prism, world_pos, rotation, center, axis, radius, margin, iterations, tolerance):
    """Expand the enclosing support polytope and recover both points on its nearest face."""
    _, simplex, count = _gjk(prism, world_pos, rotation, center, axis, radius, margin, iterations, tolerance)
    iterations = min(iterations, 1000)
    row = np.arange(len(center))
    verts = np.zeros((len(row), 6 + iterations, 2, 3), dtype=center.dtype)
    verts[:, :4] = simplex
    points = simplex[:, :, 0] - simplex[:, :, 1]
    line = points[:, 1] - points[:, 0]
    pole = _math.normalize(line)
    side = np.cross(np.eye(3, dtype=center.dtype)[abs(line).argmin(axis=1)], pole)
    normal = np.cross(line, points[:, 2] - points[:, 0])
    for idx in range(3):
        dirs = np.where((count == 2)[:, None], side, normal if idx == 0 else -normal)
        add = (count == 2) | ((count == 3) & (idx < 2))
        pair = _support(prism, world_pos, rotation, center, axis, dirs, radius, margin)
        verts[row[add], count[add] + idx] = pair[add]
        side = -.5 * side + np.sqrt(center.dtype.type(.75)) * np.cross(pole, side)
    initial = np.where(count == 4, 4, 5)
    points = verts[:, :5, 0] - verts[:, :5, 1]
    faces = np.broadcast_to(np.array(list(combinations(range(5), 3))), (len(row), 10, 3)).copy()
    triangle = points[row[:, None, None], faces]
    origin = triangle[:, :, 0]
    normals = np.cross(triangle[:, :, 1] - origin, triangle[:, :, 2] - origin)
    plane = _dot(normals, origin)
    normals = np.where((plane < 0)[..., None], -normals, normals)
    side = _dot(normals[:, :, None], points[:, None]) - abs(plane)[..., None]
    keep = (faces.max(axis=2) < initial[:, None]) & (count[:, None] >= 2)
    for idx in range(5):
        keep &= (side[:, :, idx] <= 0) | (initial[:, None] <= idx) | (faces == idx).any(axis=2)
    witness = np.zeros_like(simplex[:, 0])
    active = keep.any(axis=1)
    for step in range(iterations):
        pairs = verts[row[:, None, None], faces]
        triangle = pairs[..., 0, :] - pairs[..., 1, :]
        origin = triangle[:, :, 0]
        first, second = triangle[:, :, 1] - origin, triangle[:, :, 2] - origin
        normals = np.cross(first, second)
        denom = _dot(normals, normals)
        normals = normals / np.where(denom > 0, np.sqrt(denom), 1)[..., None]
        plane = _dot(normals, origin)
        normals = np.where((plane < 0)[..., None], -normals, normals)
        face = np.argmin(np.where(keep & (denom > 0), abs(plane), np.inf), axis=1)
        direction = normals[row, face]
        pair = _support(prism, world_pos, rotation, center, axis, direction, radius, margin)
        delta = pair[:, 0] - pair[:, 1]
        det = np.cross(first[row, face], second[row, face])
        weight1 = _divide(_dot(np.cross(second[row, face], origin[row, face]), det), denom[row, face])
        weight2 = _divide(_dot(np.cross(origin[row, face], first[row, face]), det), denom[row, face])
        bary = np.stack((1 - weight1 - weight2, weight1, weight2), axis=1)
        witness[active] = (pairs[row, face] * bary[..., None, None]).sum(axis=1)[active]
        active &= _dot(delta, direction) - abs(plane[row, face]) >= tolerance
        if not active.any():
            break
        visible = keep & (_dot(delta[:, None] - origin, normals) > 0) & active[:, None]
        edges = np.stack((faces, np.roll(faces, -1, axis=2)), axis=-1).reshape(len(row), -1, 2)
        codes = edges.min(axis=2) * verts.shape[1] + edges.max(axis=2)
        codes = np.where(np.repeat(visible, 3, axis=1), codes, -1)
        order = codes.argsort(axis=1)
        codes = codes[row[:, None], order]
        boundary = (codes >= 0) & (codes != np.roll(codes, 1, axis=1)) & (codes != np.roll(codes, -1, axis=1))
        vertex = 5 + step
        verts[:, vertex] = pair
        added = np.concatenate((edges[row[:, None], order], np.full((*order.shape, 1), vertex)), axis=-1)
        faces = np.concatenate((faces, added), axis=1)
        keep = np.concatenate((keep & ~visible, boundary), axis=1)
        order = np.argsort(~keep, axis=1, stable=True)[:, :max(1, keep.sum(axis=1).max())]
        faces, keep = faces[row[:, None], order], keep[row[:, None], order]
        active &= keep.any(axis=1)
    return witness


def _limit_contacts(valid, dist, pos):
    crowded = valid.sum(axis=1) > 50
    if not crowded.any():
        return valid
    best = np.argmin(np.where(valid, dist, np.inf), axis=1)
    row = np.arange(len(best))
    selected = np.zeros_like(valid)
    nearest = np.full_like(dist, np.inf)
    for _ in range(50):
        selected[row, best] = True
        delta = pos - pos[row, best][:, None]
        nearest = np.minimum(nearest, _dot(delta, delta))
        best = np.argmax(np.where(valid & ~selected, nearest, -1), axis=1)
    return np.where(crowded[:, None], selected, valid)


def _prism_contacts(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size,
                    geom, prism_index, margin, ccd_iterations, ccd_tolerance):
    dtype = capsule_pos.dtype
    height = hfield.hfield_data.astype(dtype, copy=False)
    size = hfield.hfield_size.astype(dtype, copy=False)
    rows, cols = np.subtract(height.shape, 1)
    indices = np.arange(rows * cols * 2) if prism_index is None else np.array([prism_index])
    row, col, tri = np.unravel_index(indices, (rows, cols, 2))
    grid_col = np.stack((col, col + tri, col + 1), axis=1)
    grid_row = np.stack((row + 1 - tri, row, row + 1), axis=1)
    top = np.stack((grid_col.astype(dtype) * (2 * size[0] / int(cols)) - size[0],
                    grid_row.astype(dtype) * (2 * size[1] / int(rows)) - size[1],
                    height[grid_row, grid_col] * size[2]), axis=-1)
    bottom = top.copy()
    bottom[..., 2] = -size[3]
    prisms = np.concatenate((bottom, top), axis=1)
    center = np.vecmat(capsule_pos - hfield_pos, hfield_mat)
    axis = np.vecmat(capsule_mat[..., 2], hfield_mat) * dtype.type(capsule_size[1])
    radius = dtype.type(capsule_size[0])
    extent = abs(axis) + radius + margin
    low, high = center - extent, center + extent
    valid = ((high[:, None, :2] > top.min(axis=1)[:, :2]) & (low[:, None, :2] < top.max(axis=1)[:, :2])).all(axis=-1)
    valid &= (low[:, None, 2] <= top[..., 2].max(axis=1)) & (high[:, None, 2] >= -size[3])
    dist = np.zeros(valid.shape, dtype=dtype)
    pos = np.zeros((*valid.shape, 3), dtype=dtype)
    frame = np.zeros((*valid.shape, 3, 3), dtype=dtype)
    env, slot = np.nonzero(valid)
    if len(slot):
        half_axis = capsule_mat[env, :, 2] * dtype.type(capsule_size[1])
        prism, origin, rotation, center_world = prisms[slot], hfield_pos[env], hfield_mat[env], capsule_pos[env]
        witness, _, core_count = _gjk(prism, np.zeros_like(origin), rotation, center_world - origin,
                                      half_axis, 0, 0, ccd_iterations, ccd_tolerance)
        normal, length = _math.normalize_with_norm(witness[:, 1] - witness[:, 0])
        deep = (core_count == 4) | (length <= ccd_tolerance)
        offset = length - radius
        point = origin + .5 * (witness.sum(axis=1) - radius * normal)
        if deep.any():
            shapes = (prism, origin, rotation, center_world, half_axis)
            witness = _epa(*(value[deep] for value in shapes), radius, margin, ccd_iterations, ccd_tolerance)
            normal[deep], depth = _math.normalize_with_norm(witness[:, 0] - witness[:, 1])
            offset[deep], point[deep] = margin - depth, .5 * witness.sum(axis=1)
        valid[env, slot] = offset < margin
        dist[env, slot] = offset
        pos[env, slot] = point
        frame[env, slot] = _math.make_frame(normal)
    return Contacts(valid, np.broadcast_to(np.asarray(geom, np.int32), (*valid.shape, 2)), dist, pos, frame)


def hfield_capsule_local_record(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size,
                                geom, prism_index, margin=0, ccd_iterations=35, ccd_tolerance=1e-6):
    """Return one unfiltered record per environment at 2 * (row * (ncol - 1) + col) + tri."""
    records = _prism_contacts(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size,
                              geom, index(prism_index), margin, ccd_iterations, ccd_tolerance)
    return Contacts(*(field[:, 0] for field in records))


def hfield_capsule_pair(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size,
                        geom, margin=0, ccd_iterations=35, ccd_tolerance=1e-6):
    """Return one slot per prism for batched world poses and ordered (terrain, capsule) IDs."""
    records = _prism_contacts(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size,
                              geom, None, margin, ccd_iterations, ccd_tolerance)
    return records._replace(valid=_limit_contacts(records.valid, records.dist, records.pos))
