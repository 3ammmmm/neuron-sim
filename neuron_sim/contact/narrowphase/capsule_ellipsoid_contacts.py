# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched witnesses; masked simplex and hull.
"""Single capsule–ellipsoid pair, in MuJoCo collision dispatch order."""

from itertools import combinations

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="capsule_ellipsoid_contacts",
    summary="Contact validity, distance, midpoint and frame of capsule-ellipsoid pairs, in MuJoCo collision dispatch order.",
    reference=("contacts",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.where(length > 0, length, 1)


def _triangle(first, second, third):
    edge, other = second - first, third - first
    normal = np.cross(edge, other)
    squared = _dot(normal, normal)
    denom = np.where(squared > 0, squared, 1)
    mid = _dot(np.cross(other, first), normal) / denom
    end = _dot(np.cross(first, edge), normal) / denom
    weights = np.stack((1 - mid - end, mid, end), axis=-1)
    point = normal * (_dot(normal, first) / denom)[..., None]
    return weights, point, squared > 0


def _project_triangle(first, second, third):
    edge, side, last = second - first, third - first, third - second
    normal = np.cross(last, edge)
    numerator, squared = _dot(normal, second), _dot(normal, normal)
    for alternate, vertex in ((np.cross(edge, side), first), (np.cross(side, last), third)):
        use = (squared != 0) & ((squared <= 1e-15) | (numerator == 0))
        normal = np.where(use[:, None], alternate, normal)
        numerator = np.where(use, _dot(alternate, vertex), numerator)
        squared = np.where(use, _dot(alternate, alternate), squared)
    point = normal * (numerator / np.where(squared != 0, squared, 1))[:, None]
    minors = np.cross(edge, side)
    axis = np.argmax(abs(minors), axis=-1)
    rows = np.arange(len(axis))
    first, second, third = first - point, second - point, third - point
    areas = np.stack([np.cross(left, right)[rows, axis] for left, right in
                      ((second, third), (third, first), (first, second))], axis=-1)
    return areas, point, np.where(squared > 0, minors[rows, axis], 0)


def _subdistance(vertices):
    """Reduce only through faces across which the origin lies, as in S3D/S2D/S1D."""
    degree = vertices.shape[1]
    rows = np.arange(len(vertices))
    if degree == 1:
        return np.ones_like(vertices[:, :, 0]), vertices[:, 0]
    if degree == 2:
        first, second = vertices.transpose(1, 0, 2)
        edge = second - first
        squared = _dot(edge, edge)
        scale = _dot(second, edge) / np.where(squared >= 1e-30, squared, 1)
        point = second - scale[:, None] * edge
        axis = 2 - np.argmax(abs(edge[:, ::-1]), axis=-1)
        span = edge[rows, axis]
        areas = np.stack(((second - point)[rows, axis], (point - first)[rows, axis]), axis=-1)
        inside = (np.sign(areas) == np.sign(span[:, None])) & (span[:, None] != 0) & (squared[:, None] >= 1e-30)
        both = inside.all(axis=-1)
        weights = np.where(both[:, None], areas / np.where(span != 0, span, 1)[:, None],
                           np.stack((inside[:, 0], ~inside[:, 0]), axis=-1))
        return weights, np.where(both[:, None], point, np.where(inside[:, :1], first, second))
    if degree == 3:
        areas, point, determinant = _project_triangle(*vertices.transpose(1, 0, 2))
    else:
        first, second, third, fourth = vertices.transpose(1, 0, 2)
        last_face = np.cross(third, fourth)
        areas = np.stack((-_dot(second, last_face), _dot(first, last_face),
                          -_dot(first, np.cross(second, fourth)), _dot(first, np.cross(second, third))), axis=-1)
        determinant = areas.sum(axis=-1)
        point = np.zeros_like(vertices[:, 0])
    inside = (np.sign(areas) == np.sign(determinant[:, None])) & (areas != 0)
    total = areas.sum(axis=-1)
    weights = areas / np.where(total != 0, total, 1)[:, None]
    best = np.full(len(rows), np.inf, vertices.dtype)
    for index in range(degree):
        outside = rows[~inside[:, index]]
        if not len(outside):
            continue
        face = np.delete(np.arange(degree), index)
        subset = vertices[np.ix_(outside, face)]
        bary, candidate = _subdistance(subset)
        witness = (bary[..., None] * subset).sum(axis=1)
        score = _dot(witness, witness)
        take = score < best[outside]
        selected = outside[take]
        best[selected] = score[take]
        weights[np.ix_(selected, face)] = bary[take]
        weights[selected, index] = 0
        point[selected] = candidate[take]
    return weights, point


def _closest(vertices, count):
    weights = np.zeros(vertices.shape[:2], vertices.dtype)
    point = np.zeros_like(vertices[:, 0])
    for degree in range(1, 5):
        mask = count == degree
        if mask.any():
            weights[mask, :degree], point[mask] = _subdistance(vertices[mask, :degree])
    return weights, point


def _gjk(support, initial, tolerance, iterations, *, penetration=False):
    rows = np.arange(len(initial))
    vertices = np.zeros((len(rows), 4, 2, 3), initial.dtype)
    count = np.zeros(len(rows), int)
    weights = np.zeros(vertices.shape[:2], initial.dtype)
    direction = np.where((np.linalg.norm(initial, axis=-1) >= 1e-15)[:, None], initial,
                         np.array([-1, 0, 0], initial.dtype))
    active = np.ones(len(rows), bool)
    for _ in range(iterations):
        old = np.linalg.norm(direction, axis=-1)
        pair = support(direction * (1 / np.where(old > 0, old, 1))[:, None])
        delta = pair[:, 1] - pair[:, 0]
        gap = _dot(direction, direction - delta)
        active &= (count == 0) | (gap >= 0.5 * tolerance**2)
        if not active.any():
            break
        vertices[rows[active], count[active]] = pair[active]
        updated, closest = _closest(vertices[:, :, 0] - vertices[:, :, 1], count + active)
        order = np.argsort(updated == 0, axis=-1, stable=True)
        vertices[active] = vertices[rows[:, None], order][active]
        weights[active] = updated[rows[:, None], order][active]
        count = (weights > 0).sum(axis=-1)
        direction = np.where(active[:, None], -closest, direction)
        length = np.linalg.norm(direction, axis=-1)
        minimum = np.where((count > 1) & penetration, tolerance, 1e-15)
        active &= (count < 4) & (length >= minimum) & ((count == 1) | (abs(length - old) >= 1e-15))
        if not active.any():
            break
    return vertices, count, np.sum(weights[..., None, None] * vertices, axis=1)


def _epa(support, simplex, count, tolerance, iterations):
    """Expand closest hull faces; cancel shared edges to obtain each horizon."""
    rows = np.arange(len(count))
    vertices = np.zeros((len(count), 5 + iterations, 2, 3), simplex.dtype)
    vertices[:, :4] = simplex
    delta = simplex[:, :, 0] - simplex[:, :, 1]
    axis = _unit(delta[:, 1] - delta[:, 0])
    basis = np.eye(3, dtype=simplex.dtype)[np.argmin(abs(axis), axis=-1)]
    radial = _unit(np.cross(basis, axis))
    plane = _unit(np.cross(axis, delta[:, 2] - delta[:, 0]))
    for index in range(2, 5):
        direction = np.where((count == 2)[:, None], radial, plane if index == 3 else -plane)
        replace = (count <= index) & (count < 4)
        vertices[replace, index] = support(direction)[replace]
        radial = -0.5 * radial + (3**0.5 / 2) * np.cross(axis, radial)
    vertices[count == 4, 4] = vertices[count == 4, 0]
    seeds = vertices[:, :5, 0] - vertices[:, :5, 1]
    faces = np.broadcast_to(list(combinations(range(5), 3)), (len(rows), 10, 3)).copy()
    faces[count == 3] = ((3, 0, 1), (3, 2, 0), (3, 1, 2), (4, 1, 0), (4, 0, 2), (4, 2, 1),
                         (0, 1, 2), (0, 3, 4), (1, 3, 4), (2, 3, 4))
    corner = seeds[rows[:, None, None], faces]
    normals = np.cross(corner[:, :, 1] - corner[:, :, 0], corner[:, :, 2] - corner[:, :, 0])
    height = _dot(normals[:, :, None], seeds[:, None] - corner[:, :, :1])
    other = ~np.any(faces[..., None] == np.arange(5), axis=-2)
    valid = ((np.all((height <= 0) | ~other, axis=-1) | np.all((height >= 0) | ~other, axis=-1))
             & ((count != 4)[:, None] | (faces[:, :, 2] < 4)))
    witness = np.zeros_like(simplex[:, 0])
    active = count >= 2
    upper = np.full(len(rows), np.inf, simplex.dtype)
    for step in range(iterations):
        pairs = vertices[rows[:, None, None], faces]
        corners = pairs[..., 0, :] - pairs[..., 1, :]
        first, second, third = corners.transpose(2, 0, 1, 3)
        normal = np.cross(first - second, second - third)
        squared = _dot(normal, normal)
        projection = normal * (_dot(second, normal) / np.where(squared > 0, squared, 1))[..., None]
        depth2 = _dot(projection, projection)
        depth = np.where(valid & (depth2 > 0), depth2, np.inf)
        pick = np.argmin(depth, axis=-1)
        lower = np.sqrt(depth[rows, pick])
        active &= np.isfinite(lower) & (lower <= upper)
        if not active.any():
            break
        bary, _, _ = _triangle(*corners[rows, pick].transpose(1, 0, 2))
        witness[active] = (bary[..., None, None] * pairs[rows, pick]).sum(axis=1)[active]
        direction = projection[rows, pick] / np.where(lower > 0, lower, 1)[:, None]
        new = support(direction)
        next_index = 5 + step
        vertices[:, next_index] = new
        diff = new[:, 0] - new[:, 1]
        bound = _dot(direction, diff)
        upper = np.minimum(bound, upper)
        active &= bound - lower >= tolerance
        if not active.any():
            break
        visible = valid & (_dot(projection, diff[:, None]) - depth2 > 1e-15) & active[:, None]
        edges = np.stack((faces, np.roll(faces, -1, axis=-1)), axis=-1).reshape(len(rows), -1, 2)
        key = edges.min(axis=-1) * vertices.shape[1] + edges.max(axis=-1)
        key = np.where(np.repeat(visible, 3, axis=-1), key, -1)
        order = np.argsort(key, axis=-1)
        key = key[rows[:, None], order]
        horizon = (key >= 0) & (key != np.roll(key, 1, axis=-1)) & (key != np.roll(key, -1, axis=-1))
        new_faces = np.concatenate((np.full((*key.shape, 1), next_index), edges[rows[:, None], order]), axis=-1)
        faces = np.concatenate((faces, new_faces), axis=1)
        valid = np.concatenate((valid & ~visible, horizon), axis=1)
        keep = np.argsort(~valid, axis=-1, stable=True)[:, :max(1, valid.sum(axis=-1).max())]
        faces, valid = faces[rows[:, None], keep], valid[rows[:, None], keep]
    return witness


def contacts(capsule_pos, capsule_mat, capsule_size, ellipsoid_pos, ellipsoid_mat, ellipsoid_size,
             margin=0, *, ccd_tolerance=1e-6, ccd_iterations=35):
    """Return (valid, dist, pos, frame) with broadcast batch axes and no slot axis.

    Matrices map local to world; sizes are MuJoCo geom_size. Invalid rows
    have zero payload. Normals point from capsule to ellipsoid.
    """
    batch = np.broadcast_shapes(capsule_pos.shape[:-1], capsule_mat.shape[:-2], capsule_size.shape[:-1],
                                ellipsoid_pos.shape[:-1], ellipsoid_mat.shape[:-2], ellipsoid_size.shape[:-1],
                                np.shape(margin))

    def flatten(value, tail):
        return np.broadcast_to(value, batch + tail).reshape((-1,) + tail)

    origin = flatten(capsule_pos, (3,))
    center = flatten(ellipsoid_pos, (3,))
    offset = center - origin
    axis = flatten(capsule_mat[..., 2], (3,))
    rotation = flatten(ellipsoid_mat, (3, 3))
    size = flatten(ellipsoid_size, (3,))
    radius = flatten(capsule_size[..., 0], ())
    half = flatten(capsule_size[..., 1], ())
    margin = flatten(np.asarray(margin, dtype=origin.dtype), ())

    def ellipsoid_support(direction, translation):
        local = _dot(rotation.swapaxes(1, 2), -direction[:, None]) * size
        norm2 = _dot(local, local)
        ell = local * ((1 / np.sqrt(np.where(norm2 >= 1e-30, norm2, 1)))[:, None] * size)
        return translation + np.where((norm2 >= 1e-30)[:, None], _dot(rotation, ell[:, None]),
                                 rotation[:, :, 0] * size[:, :1])

    def line_support(direction):
        endpoint = np.where(_dot(axis, direction) >= 0, half, -half)
        return np.stack((endpoint[:, None] * axis, ellipsoid_support(direction, offset)), axis=1)

    _, core_count, pair = _gjk(line_support, offset, ccd_tolerance, ccd_iterations)
    normal = _unit(pair[:, 1] - pair[:, 0])
    length = np.linalg.norm(pair[:, 1] - pair[:, 0], axis=-1)
    dist = length - radius
    pos = origin + ((pair[:, 0] + radius[:, None] * normal) + pair[:, 1]) * 0.5
    deep = (core_count == 4) | (length <= ccd_tolerance)
    if deep.any():
        capsule_rotation = flatten(capsule_mat, (3, 3))

        def full_support(direction):
            local = np.einsum('nji,nj->ni', capsule_rotation, direction)
            cap = radius[:, None] * local
            cap[:, 2] += np.where(local[:, 2] >= 0, half, -half)
            first = origin + np.einsum('nij,nj->ni', capsule_rotation, cap)
            second = ellipsoid_support(direction, center)
            padding = (0.5 * margin[:, None]) * direction
            return np.stack((first + padding, second - padding), axis=1)

        simplex, count, _ = _gjk(full_support, offset, ccd_tolerance, ccd_iterations, penetration=True)
        pair = _epa(full_support, simplex, np.where(deep, count, 0), ccd_tolerance, ccd_iterations)
        delta = pair[:, 0] - pair[:, 1]
        dist = np.where(deep, margin - np.linalg.norm(delta, axis=-1), dist)
        normal = np.where(deep[:, None], _unit(delta), normal)
        pos = np.where(deep[:, None], pair.sum(axis=1) * 0.5, pos)
    valid = dist < margin
    frame = _math.make_frame(normal)
    return (valid.reshape(batch), np.where(valid, dist, 0).reshape(batch),
            np.where(valid[:, None], pos, 0).reshape(batch + (3,)),
            np.where(valid[:, None, None], frame, 0).reshape(batch + (3, 3)))
