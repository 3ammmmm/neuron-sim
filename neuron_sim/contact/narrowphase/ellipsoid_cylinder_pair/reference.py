# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map.
"""Zero-margin narrow phase for one ordered ellipsoid–cylinder pair."""

from itertools import combinations

import numpy as np

from neuron_sim.primitives.vector_math.reference import make_frame, norm, normalize, safe_div
from neuron_sim.contact.narrowphase.native_cylinder_pair.reference import _affine, _encloses, _project_plane, _volumes


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _support(direction, ellipsoid_pos, ellipsoid_mat, ellipsoid_size, cylinder_pos, cylinder_mat, cylinder_size):
    local = np.einsum('...ij,...i->...j', ellipsoid_mat, direction) * ellipsoid_size
    length = norm(local)
    first = local * (safe_div(np.ones_like(length), length)[:, None] * ellipsoid_size)
    first = np.where((length < 1e-15)[:, None], ellipsoid_size * np.eye(3, dtype=local.dtype)[0], first)
    first = ellipsoid_pos + np.einsum('...ij,...j->...i', ellipsoid_mat, first)
    local = -np.einsum('...ij,...i->...j', cylinder_mat, direction)
    radial = local[..., :2]
    length = norm(radial)
    local[..., :2] = radial * np.where(length >= 1e-15, safe_div(cylinder_size[..., 0], length), 0)[:, None]
    local[..., 2] = np.where(local[..., 2] >= 0, cylinder_size[..., 1], -cylinder_size[..., 1])
    return first, cylinder_pos + np.einsum('...ij,...j->...i', cylinder_mat, local)


def _expand(owner, faces, mapped, visible, closest, active, vertex):
    """Walk C's horizon depth first; delete mapped faces by swapping in the tail."""
    rows = np.flatnonzero(active)
    count = len(active)
    stride = 2 * vertex
    next_corner = np.roll(faces, -1, axis=1)
    edge_id = np.arange(faces.size).reshape(-1, 3)
    lookup = np.empty((count, vertex, vertex), int)
    lookup[owner[:, None], faces, next_corner] = edge_id
    adjacent = lookup[owner[:, None], next_corner, faces]

    ordered = np.flatnonzero(mapped)
    ordered = ordered[np.argsort(owner[ordered], kind='stable')]
    length = np.bincount(owner[ordered], minlength=count)
    rank = np.full(len(faces), -1)
    rank[ordered] = np.arange(len(ordered)) - np.repeat(np.cumsum(length) - length, length)
    face_map = np.full((count, stride), -1)
    face_map[owner[ordered], rank[ordered]] = ordered

    def remove(ids):
        take = ids[rank[ids] >= 0]
        env = owner[take]
        length[env] -= 1
        last = face_map[env, length[env]]
        face_map[env, rank[take]] = last
        rank[last] = rank[take]
        rank[take] = -1

    deleted = np.zeros(len(faces), bool)
    root = closest[rows]
    remove(root)
    deleted[root] = True
    stack = np.empty((count, stride + 3), int)
    stack[rows, :3] = adjacent[root, ::-1]
    top = 3 * active.astype(int)
    horizon = []
    while rows.size:
        top[rows] -= 1
        edge = stack[rows, top[rows]]
        face, corner = np.divmod(edge, 3)
        boundary = ~deleted[face] & ~visible[face]
        horizon.append(edge[boundary])
        visit = ~deleted[face] & visible[face]
        env, face, corner = rows[visit], face[visit], corner[visit]
        remove(face)
        deleted[face] = True
        stack[env, top[env]] = adjacent[face, (corner + 2) % 3]
        stack[env, top[env] + 1] = adjacent[face, (corner + 1) % 3]
        top[env] += 2
        rows = np.flatnonzero(top)

    kept = face_map[np.arange(stride) < length[:, None]]
    kept = kept[active[owner[kept]]]
    outside = np.flatnonzero(active[owner] & ~mapped & ~deleted)
    edge = np.concatenate(horizon)
    added = np.column_stack((np.full(len(edge), vertex), next_corner.flat[edge], faces.flat[edge]))
    return (np.r_[owner[kept], owner[outside], owner[edge // 3]], np.vstack((faces[kept], faces[outside], added)),
            np.r_[np.ones(len(kept), bool), np.zeros(len(outside), bool), np.ones(len(edge), bool)])


def _projection(start, end, tip, center):
    """attachFace projects in reversed corner order before orienting outward."""
    first, second = end - tip, start - end
    normal = np.cross(second, first)
    numerator, denominator = _dot(normal, end), _dot(normal, normal)
    for other, corner in ((np.cross(first, start - tip), tip), (np.cross(start - tip, second), start)):
        retry = (denominator != 0) & ((numerator == 0) | (denominator <= 1e-15))
        normal = np.where(retry[:, None], other, normal)
        numerator = np.where(retry, _dot(other, corner), numerator)
        denominator = np.where(retry, _dot(other, other), denominator)
    point = normal * safe_div(numerator, denominator)[:, None]
    return np.where((_dot(point, start - center) < 0)[:, None], -point, point)


_EDGES = np.array(list(combinations(range(4), 2)))
_FACES = np.array(list(combinations(range(4), 3)))
_FEATURES = np.vstack((np.repeat(np.arange(4)[:, None], 3, axis=1), _EDGES[:, [0, 1, 1]], _FACES))


def _recover_hull(vertices, witnesses, size):
    """If the pole segment misses the equator, use the hull of the five supports."""
    equator = vertices[:, :3] - vertices[:, 3, None]
    pole = vertices[:, 4] - vertices[:, 3]
    volumes = _dot(equator, np.cross(np.roll(equator, -1, axis=1), pole[:, None]))
    missing = (size == 3) & (volumes.min(axis=1) < 0) & (volumes.max(axis=1) > 0)
    swap = missing & ((volumes < -1e-15).sum(axis=1) == 2)
    tetra = missing & ~swap
    order = np.broadcast_to(np.arange(5), (len(size), 5)).copy()
    hexahedra = np.array(((2, 4, 3, 0, 1), (0, 4, 3, 1, 2), (1, 4, 3, 2, 0)))
    tetrahedra = np.array(((0, 1, 3, 4, 2), (1, 2, 3, 4, 0), (2, 0, 3, 4, 1)))
    order[swap] = hexahedra[np.argmax(volumes[swap], axis=1)]
    order[tetra] = tetrahedra[np.argmin(volumes[tetra], axis=1)]
    rows = np.arange(len(size))[:, None]
    vertices[:, :5] = vertices[rows, order]
    witnesses[:, :5] = witnesses[rows, order]
    size[tetra] = 4


def _closest(simplex, size):
    """Project the origin onto each present feature and keep the closest admissible one."""
    start, end = np.moveaxis(simplex[:, _EDGES], 2, 0)
    edge = end - start
    fraction = safe_div(-_dot(start, edge), _dot(edge, edge))
    lines = end - safe_div(_dot(end, edge), _dot(edge, edge))[..., None] * edge
    start, end, tip = np.moveaxis(simplex[:, _FACES], 2, 0)
    area = np.cross(end - start, tip - start)
    planes = _project_plane(start, end, tip)
    inside = np.all(_affine(start, end, tip, planes) > 0, axis=-1)
    points = np.concatenate((simplex, lines, planes), axis=1)
    eligible = np.column_stack((np.ones(simplex.shape[:2], dtype=bool), (fraction > 0) & (fraction < 1), inside))
    eligible &= _FEATURES[:, -1] < size[:, None]
    choice = np.argmin(np.where(eligible, _dot(points, points), np.inf), axis=1)
    opposite = simplex[:, [3, 2, 1, 0]]
    enclosed = (size == 4) & np.all(_dot(area, start) * _dot(area, opposite - start) < 0, axis=1)
    reduced = 1 + (choice >= 4).astype(int) + (choice >= 10)
    return points[np.arange(len(size)), choice], _FEATURES[choice], reduced, enclosed


def _repair_ring(vertices, witnesses, poses, lines):
    """Repair a two-point seed whose equator does not surround the pole segment."""
    poles, ring = vertices[:, :2], vertices[:, 2:5]
    axis = poles[:, 1] - poles[:, 0]
    tolerance = 1e-15 * norm(axis)[:, None] ** 3
    volumes = _volumes(poles, ring)
    repair = lines & ~_encloses(volumes, tolerance)
    if np.any(repair):
        rows = np.arange(len(lines))
        order = (np.argmin(volumes, axis=1)[:, None] + np.arange(3)) % 3
        ordered = ring[rows[:, None], order]
        edge = ordered[:, 1] - ordered[:, 0]
        sign = np.where(_dot(ordered[:, 2] - poles[:, 0], axis) >= .5 * _dot(axis, axis), 1, -1)
        tilt = .001 * sign.astype(axis.dtype) * norm(edge)
        first, second = _support(normalize(np.cross(edge, axis) + tilt[:, None] * axis), *poses)
        for slot in range(3):
            trial = ordered.copy()
            trial[:, slot] = first - second
            use = repair & _encloses(_volumes(poles, trial), tolerance)
            dest = rows[use], 2 + order[use, slot]
            vertices[dest] = (first - second)[use]
            witnesses[dest] = np.stack((first[use], second[use]), axis=1)
            repair &= ~use
    return ~lines | _encloses(_volumes(poles, ring), 0)


def _seed(delta, poses, vertices, witnesses, iterations, tolerance):
    """GJK distance simplex; lift line and triangle hits into EPA bipyramids."""
    rows = np.arange(len(delta))
    simplex = np.zeros((len(delta), 4, 3), dtype=delta.dtype)
    pairs = np.zeros_like(witnesses[:, :4])
    size = np.zeros(len(delta), dtype=int)
    search = np.ones(len(delta), dtype=bool)
    hit = np.zeros_like(search)
    point = np.where((norm(delta) < 1e-15)[:, None], np.eye(3, dtype=delta.dtype)[0], delta)
    for _ in range(iterations):
        direction = -point * safe_div(np.ones_like(size, dtype=delta.dtype), norm(point))[:, None]
        first, second = _support(direction, *poses)
        support = first - second
        search &= _dot(point, support) <= 0
        search &= (size == 0) | (_dot(point, point - support) >= .5 * tolerance**2)
        if not np.any(search):
            break
        simplex[rows[search], size[search]] = support[search]
        pairs[rows[search], size[search]] = np.stack((first[search], second[search]), axis=1)
        size[search] += 1
        previous = norm(point)
        closest, feature, reduced, enclosed = _closest(simplex, size)
        point = np.where(search[:, None], closest, point)
        reduce = search & ~enclosed
        simplex[reduce, :3] = simplex[rows[reduce, None], feature[reduce]]
        pairs[reduce, :3] = pairs[rows[reduce, None], feature[reduce]]
        size[reduce] = reduced[reduce]
        length = norm(point)
        near = (length <= tolerance) & (size > 1)
        hit |= search & (enclosed | near)
        search &= ~(enclosed | near | (np.abs(length - previous) < 1e-15))
        if not np.any(search):
            break

    first, second = _support(-normalize(point), *poses)
    hit &= (size == 4) | (norm(point) < 1e-15) | (_dot(point, first - second) <= 0)
    vertices[:, :4] = simplex
    witnesses[:, :4] = pairs
    edge = simplex[:, 1] - simplex[:, 0]
    axis = normalize(edge)
    identity = np.eye(3, dtype=delta.dtype)
    perp = identity[np.argmin(np.abs(edge), axis=1)]
    radial = np.cross(perp, edge)
    rotation = (1.5 * (axis[:, :, None] * axis[:, None, :]) - 0.5 * identity
                + 0.86602540378 * np.cross(identity, axis[:, None, :]))
    face_axis = np.cross(simplex[:, 1] - simplex[:, 0], simplex[:, 2] - simplex[:, 0])
    for index in range(2, 5):
        direction = np.where((size == 2)[:, None], radial, face_axis if index == 3 else -face_axis)
        first, second = _support(normalize(direction), *poses)
        add = (size <= index) & (size != 4)
        vertices[add, index] = (first - second)[add]
        witnesses[add, index] = np.stack((first[add], second[add]), axis=1)
        radial = np.sum(rotation * radial[:, None, :], axis=2)

    if np.any(hit & (size == 2)):
        hit &= _repair_ring(vertices, witnesses, poses, hit & (size == 2))
    _recover_hull(vertices, witnesses, size)
    templates = ((), (), ((0, 2, 3), (0, 4, 2), (0, 3, 4), (1, 3, 2), (1, 2, 4), (1, 4, 3)),
                 ((3, 0, 1), (3, 2, 0), (3, 1, 2), (4, 1, 0), (4, 0, 2), (4, 2, 1)),
                 ((0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1)))
    owners, facets = [], []
    for dimension in (2, 3, 4):
        take = rows[hit & (size == dimension)]
        owners.append(np.repeat(take, len(templates[dimension])))
        facets.append(np.tile(templates[dimension], (len(take), 1)))
    owner, faces = np.concatenate(owners), np.vstack(facets)
    center = np.where((size == 4)[:, None], vertices[:, :4].mean(axis=1), vertices[:, :5].mean(axis=1))
    return owner, faces, hit, center


def ellipsoid_cylinder_pair(ellipsoid_pos, ellipsoid_mat, ellipsoid_size,
                            cylinder_pos, cylinder_mat, cylinder_size, *, ccd_iterations=35, ccd_tolerance=1e-6):
    """Return (valid, dist, pos, frame) in input order, with one row per environment.

    Matrices map local to world; sizes are semiaxes and (radius, half-length).
    Only valid rows carry contact geometry. No contact layout is required.
    """
    count = len(ellipsoid_pos)
    dtype = ellipsoid_pos.dtype
    delta = ellipsoid_pos - cylinder_pos
    limit = min(ccd_iterations, 1000)
    vertices = np.zeros((count, limit + 5, 3), dtype=dtype)
    witnesses = np.zeros((count, limit + 5, 2, 3), dtype=dtype)
    poses = ellipsoid_pos, ellipsoid_mat, ellipsoid_size, cylinder_pos, cylinder_mat, cylinder_size
    owner, faces, active, center = _seed(delta, poses, vertices, witnesses, ccd_iterations, ccd_tolerance)
    mapped = np.ones(len(faces), bool)
    rows = np.arange(count)
    dist = np.zeros(count, dtype=dtype)
    pos = np.zeros_like(delta)
    final_faces = np.zeros((count, 3), dtype=int)
    final_projection = np.zeros_like(delta)
    low_bound = np.full(count, -np.inf, dtype=dtype)
    high_bound = -low_bound

    for vertex in range(5, limit + 5):
        if not np.any(active):
            break
        triangles = vertices[owner[:, None], faces]
        start, end, tip = np.moveaxis(triangles, 1, 0)
        projection = _projection(start, end, tip, center[owner])
        depth = _dot(projection, projection)
        if vertex > 5:
            mapped &= (faces[:, 0] != vertex - 1) | ((depth >= low_bound[owner]) & (depth <= high_bound[owner]))
        lower = np.full(count, np.inf, dtype=dtype)
        np.minimum.at(lower, owner[mapped], depth[mapped])
        active &= np.isfinite(lower) & (lower > 0) & (lower <= high_bound)
        if not np.any(active):
            break
        closest = np.full(count, len(faces), dtype=int)
        matches = np.flatnonzero(mapped & (depth == lower[owner]))
        np.minimum.at(closest, owner[matches], matches)
        closest[~active] = 0
        distance = np.sqrt(np.where(active, lower, 1))
        direction = safe_div(projection[closest], distance[:, None])
        first, second = _support(direction, *poses)
        point = first - second
        upper = _dot(point, projection[closest]) / distance
        if vertex == 5:
            active &= upper >= distance - ccd_tolerance
        finished = active & ((upper - distance < ccd_tolerance) | (vertex == limit + 4))
        selected = closest[active]
        final_faces[active] = faces[selected]
        final_projection[active] = projection[selected]
        dist[active] = -distance[active]
        low_bound = lower
        high_bound = np.minimum(high_bound, upper**2)
        active &= ~finished
        if not np.any(active):
            break
        vertices[:, vertex] = point
        witnesses[:, vertex] = np.stack((first, second), axis=1)
        visible = _dot(projection, point[owner]) - depth > 1e-15 * np.maximum(1, np.sqrt(depth))
        owner, faces, mapped = _expand(owner, faces, mapped, visible, closest, active, vertex)

    valid = dist < 0
    indices = rows[valid, None], final_faces[valid]
    corners = vertices[indices]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    axis = np.argmax(np.abs(area), axis=1)
    offset = corners - final_projection[valid, None]
    minors = np.cross(np.roll(offset, -1, axis=1), np.roll(offset, 1, axis=1))
    weights = np.take_along_axis(minors, axis[:, None, None], axis=2)
    weights = safe_div(weights, weights.sum(axis=1, keepdims=True))
    first, second = np.moveaxis((weights[..., None] * witnesses[indices]).sum(axis=1), 1, 0)
    normal = np.zeros_like(delta)
    projected = final_projection[valid].copy()
    plane = _dot(projected, corners[:, 0])
    flipped = plane < 0
    dominant = rows[:len(axis)], axis
    projected[dominant] -= np.where(flipped, safe_div(2 * _dot(projected, projected), projected[dominant]), 0)
    normal[valid] = projected
    pos[valid] = 0.5 * (first + second)
    return valid, dist, pos, make_frame(normal)
