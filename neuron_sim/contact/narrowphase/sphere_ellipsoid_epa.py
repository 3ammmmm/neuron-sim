# Copyright 2024 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched simplices and horizons; batched support maps.
"""Pair-local native CCD penetration witnesses for sphere centers inside ellipsoids."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.reference import make_frame

OPERATOR = Operator(
    name="sphere_ellipsoid_epa",
    summary="Penetration depth and witness points of a sphere whose center lies inside an ellipsoid.",
    reference=("sphere_ellipsoid_epa",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
_SIDES = np.array([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
_FEATURES = np.array([1, 2, 4, 8, *(2**_EDGES).sum(axis=1), *(2**_SIDES).sum(axis=1), 15])


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _divide(num, den):
    return num / np.where(den != 0, den, 1)


def _unit(vec):
    return _divide(vec, np.sqrt(_dot(vec, vec))[..., None])


def _plane(first, second, third):
    edge21, edge31, edge32 = second - first, third - first, third - second
    normal = np.cross(edge32, edge21)
    height = _dot(normal, second)
    norm2 = _dot(normal, normal)
    fallback = (norm2 != 0) & ((height == 0) | (norm2 <= 1e-15))
    for alternative, anchor in ((np.cross(edge21, edge31), first), (np.cross(edge31, edge32), third)):
        normal = np.where(fallback[..., None], alternative, normal)
        height = np.where(fallback, _dot(alternative, anchor), height)
        norm2 = np.where(fallback, _dot(alternative, alternative), norm2)
        fallback &= (norm2 != 0) & ((height == 0) | (norm2 <= 1e-15))
    return normal * _divide(height, norm2)[..., None]


def _weights(first, second, third, point):
    axis = np.argmax(np.abs(np.cross(second - first, third - first)), axis=-1)[..., None]
    relative = (first - point, second - point, third - point)
    areas = np.concatenate([np.take_along_axis(np.cross(relative[left], relative[right]), axis, -1)
                            for left, right in ((1, 2), (2, 0), (0, 1))], axis=-1)
    return _divide(areas, areas.sum(axis=-1, keepdims=True))


def _closest(vertices, count):
    """Reduce the simplex to the feature containing its closest point."""
    start, end = (vertices[:, column] for column in _EDGES.T)
    edge = end - start
    weight = _divide(_dot(end, edge), _dot(edge, edge))
    on_edge = end - edge * weight[..., None]
    first, second, third = (vertices[:, column] for column in _SIDES.T)
    on_face = _plane(first, second, third)
    interior = (_weights(first, second, third, on_face) > 0).all(axis=-1)
    volumes = _dot(first, np.cross(second, third))
    volumes[:, 1::2] *= -1
    contains = (volumes > 0).all(axis=-1) | (volumes < 0).all(axis=-1)
    candidates = np.concatenate((vertices, on_edge, on_face, np.zeros_like(vertices[:, :1])), axis=1)
    valid = np.concatenate((np.ones(vertices.shape[:2], bool), (weight > 0) & (weight < 1),
                            interior, contains[:, None]), axis=1)
    valid &= _FEATURES < (1 << count[:, None])
    best = np.argmin(np.where(valid, _dot(candidates, candidates), np.inf), axis=1)
    return candidates[np.arange(len(count)), best], (_FEATURES[best, None] & (1 << np.arange(4))) != 0


def _seed(support, delta, interior, iterations, tolerance):
    """Restart full-radius GJK and complete segment/triangle simplices with support poles."""
    rows = np.arange(len(delta))
    simplex = np.zeros((len(delta), 5, 9), dtype=delta.dtype)
    count = np.zeros(len(delta), int)
    point = np.where((np.linalg.norm(delta, axis=-1) < 1e-15)[:, None],
                     np.eye(3, dtype=delta.dtype)[0], delta)
    active = interior.copy()
    for _ in range(iterations):
        vertex = support(-point * _divide(1, np.linalg.norm(point, axis=-1))[:, None])
        simplex[rows, count] = np.where(active[:, None], vertex, simplex[rows, count])
        trial, keep = _closest(simplex[:, :4, :3], count + active)
        ranks = np.cumsum(keep, axis=1)
        order = np.argmax(keep[:, :, None] & (ranks[:, :, None] == np.arange(1, 5)), axis=1)
        simplex[:, :4] = np.where(active[:, None, None], simplex[rows[:, None], order], simplex[:, :4])
        count = np.where(active, keep.sum(axis=1), count)
        point = trial
        active &= np.linalg.norm(point, axis=-1) >= tolerance

    first, second, third = (simplex[:, index, :3] for index in range(3))
    segment = second - first
    axis = _unit(segment)
    basis = np.eye(3, dtype=delta.dtype)[np.argmin(np.abs(segment), axis=-1)]
    radial = np.cross(basis, segment)
    for index in (2, 3, 4):
        simplex[:, index] = np.where((count == 2)[:, None], support(_unit(radial)), simplex[:, index])
        radial = -0.5 * radial + 0.86602540378 * np.cross(axis, radial)
    normal = np.cross(second - first, third - first)
    simplex[:, 3] = np.where((count == 3)[:, None], support(_unit(normal)), simplex[:, 3])
    simplex[:, 4] = np.where((count == 3)[:, None], support(_unit(-normal)), simplex[:, 4])
    return simplex, np.where(active, 0, count)


def _initial_faces(simplex, count):
    """Keep C's directed faces; only a nonstandard hull needs winding correction."""
    sides = np.array([(0, 2, 3), (0, 4, 2), (0, 3, 4), (1, 3, 2), (1, 2, 4), (1, 4, 3),
                      (0, 1, 2), (0, 1, 3), (0, 1, 4), (2, 3, 4)])
    order = np.where((count == 3)[:, None], [3, 4, 0, 1, 2], np.arange(5))
    faces = order[:, sides]
    tetra = ((0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1))
    faces[:, :4] = np.where((count == 4)[:, None, None], tetra, faces[:, :4])
    points = simplex[:, :, :3]
    triangle = points[np.arange(len(count))[:, None, None], faces]
    normal = np.cross(triangle[:, :, 1] - triangle[:, :, 0], triangle[:, :, 2] - triangle[:, :, 0])
    heights = _dot(normal[:, :, None], points[:, None] - triangle[:, :, :1])
    rest = np.all(faces[..., None] != np.arange(5), axis=2)
    hull = np.all((heights >= 0) | ~rest, axis=-1) | np.all((heights <= 0) | ~rest, axis=-1)
    live = (count >= 2)[:, None] & np.where((count == 4)[:, None], np.arange(10) < 4, hull)
    reverse = live[:, 6:].any(axis=1)[:, None] & (_dot(normal, triangle[:, :, 0]) < 0)
    return np.where(reverse[..., None], faces[:, :, ::-1], faces), live


def _horizon(faces, visible, capacity, edge_limit):
    """Pack the unpaired directed edges of the visible patch into fixed slots."""
    rows = np.arange(len(faces))[:, None]
    ends = faces[:, :, [1, 2, 0]]
    seen = np.zeros((len(faces), capacity + 1, capacity), bool)
    seen[rows[:, :, None], np.where(visible[:, :, None], faces, capacity), ends] = True
    rim = visible[:, :, None] & ~seen[rows[:, :, None], ends, faces]
    rim = rim.reshape(len(faces), faces.shape[1] * 3)
    rank = np.cumsum(rim, axis=1) - 1
    packed = np.zeros((len(faces), edge_limit + 1), int)
    packed[rows, np.where(rim, np.minimum(rank, edge_limit), edge_limit)] = np.arange(rim.shape[1])
    parent, edge = np.divmod(packed[:, :edge_limit], 3)
    return faces[rows, parent, edge], ends[rows, parent, edge], rim.sum(axis=1)


def _expand(support, simplex, count, iterations, tolerance):
    """Expand the nearest face; edges with no visible reverse edge form the horizon."""
    batch = len(count)
    lanes = np.arange(batch)
    rows = lanes[:, None]
    edge_limit = 24 + max(0, iterations - 35)
    face_limit = 10 + 6 * iterations
    capacity = 5 + iterations
    vertices = np.zeros((batch, capacity, 9), dtype=simplex.dtype)
    vertices[:, :5] = simplex
    faces = np.zeros((batch, face_limit + 1, 3), int)
    live = np.zeros(faces.shape[:2], bool)
    faces[:, :10], live[:, :10] = _initial_faces(simplex, count)

    def project(indices):
        triangle = vertices[rows[:, :, None], indices, :3]
        return _plane(triangle[:, :, 2], triangle[:, :, 1], triangle[:, :, 0])

    projected = project(faces)
    dist2 = _dot(projected, projected)
    eligible = live & (dist2 > 0)
    used = np.full(batch, 10)
    upper2 = np.full(batch, np.inf, dtype=simplex.dtype)
    depth = np.zeros(batch, dtype=simplex.dtype)
    nearest = np.zeros(batch, dtype=int)
    active = count >= 2
    for step in range(min(iterations, 1000)):
        best = np.argmin(np.where(eligible, dist2, np.inf), axis=1)
        lower2 = dist2[lanes, best]
        active &= eligible.any(axis=1) & (lower2 <= upper2)
        nearest = np.where(active, best, nearest)
        lower = np.sqrt(lower2)
        depth = np.where(active, -lower, depth)
        point = projected[lanes, best]
        vertex = support(_divide(point, lower[:, None]))
        upper = _divide(_dot(point, vertex[:, :3]), lower)
        upper2 = np.minimum(upper2, upper * upper)
        active &= upper - lower >= tolerance

        visible = live & (_dot(projected, vertex[:, None, :3]) - dist2 > 1e-15 * np.maximum(1, np.sqrt(dist2)))
        visible[lanes, best] = True
        start, end, length = _horizon(faces, visible, capacity, edge_limit)
        active &= (length >= 3) & (length <= edge_limit) & (used + length <= face_limit)
        adding = active[:, None] & (np.arange(edge_limit) < length[:, None])
        target = np.where(adding, used[:, None] + np.arange(edge_limit), face_limit)
        tip = 5 + step
        added = np.stack((np.full_like(start, tip), start, end), axis=-1)
        vertices[:, tip] = vertex
        faces[rows, target] = added
        direction = project(added)
        new_dist2 = _dot(direction, direction)
        projected[rows, target] = direction
        dist2[rows, target] = new_dist2
        live &= ~(visible & active[:, None])
        eligible &= live
        live[rows, target] = adding
        eligible[rows, target] = adding & (new_dist2 >= lower2[:, None]) & (new_dist2 <= upper2[:, None])
        used += np.where(active, length, 0)

    triangle = vertices[rows, faces[lanes, nearest]]
    weights = _weights(*(triangle[:, index, :3] for index in range(3)), projected[lanes, nearest])
    witnesses = np.sum(weights[..., None] * triangle[:, :, 3:], axis=1)
    return depth, *np.split(witnesses, 2, axis=-1)


def sphere_ellipsoid_epa(sphere_pos, radius, ellipsoid_pos, mat, size, *, iterations=35, tolerance=1e-6,
                        interior=None):
    """Return (valid, dist, pos, frame); exterior centers are not handled by this branch.

    Inputs broadcast over leading environment/pair axes; mat maps local to world. ``interior`` (a boolean
    mask over the flattened batch) names the poses to run; by default those whose center is strictly inside
    the ellipsoid. A center that the shallow query finds within the CCD tolerance of the surface is passed
    here explicitly: the full-radius sphere still overlaps the ellipsoid by about its radius.
    """
    shape = np.broadcast_shapes(sphere_pos.shape[:-1], np.shape(radius), ellipsoid_pos.shape[:-1],
                                mat.shape[:-2], size.shape[:-1])
    sphere, center, axes = (np.broadcast_to(value, shape + (3,)).reshape(-1, 3)
                            for value in (sphere_pos, ellipsoid_pos, size))
    rotation = np.broadcast_to(mat, shape + (3, 3)).reshape(-1, 3, 3)
    radius = np.broadcast_to(np.asarray(radius, dtype=sphere.dtype), shape).reshape(-1, 1)

    def support(direction):
        local = np.einsum('bij,bi->bj', rotation, -direction) * axes
        left = sphere + radius * direction
        scaled = local * (axes * _divide(1, np.linalg.norm(local, axis=-1, keepdims=True)))
        right = center + np.einsum('bij,bj->bi', rotation, scaled)
        return np.concatenate((left - right, left, right), axis=-1)

    delta = sphere - center
    local = np.einsum('bij,bi->bj', rotation, delta) / axes
    if interior is None:
        valid = _dot(local, local) < 1
    else:
        valid = np.broadcast_to(np.asarray(interior, bool), shape).reshape(-1).copy()
    simplex, count = _seed(support, delta, valid, iterations, tolerance)
    depth, left, right = _expand(support, simplex, count, iterations, tolerance)
    valid &= depth < 0
    midpoint = np.where(valid[:, None], (left + right) * 0.5, 0)
    frame = make_frame(left - right)
    return (valid.reshape(shape), depth.reshape(shape), midpoint.reshape(shape + (3,)),
            np.where(valid[:, None, None], frame, 0).reshape(shape + (3, 3)))
