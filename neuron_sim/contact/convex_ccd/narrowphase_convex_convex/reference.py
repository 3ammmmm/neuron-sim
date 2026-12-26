# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched support features and clipping; batched support.
"""Compute four face or edge contact candidates per convex pair."""

import numpy as np

from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import BINDING, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.convex_ccd.convex_sat import reference as _convex_sat
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.contact.narrowphase.native_cylinder_pair import reference as _native_cylinder_pair

__all__ = ['BINDING', 'candidates', 'candidates_with_validity', 'run']

_FACE_TOL = .996
_EDGE_TOL = .0888
_MINVAL = 1e-15


def _pick(points, idx):
    return np.take_along_axis(points, idx[..., None, None], axis=-2)[..., 0, :]


def _dot(left, right):
    return (left * right).sum(axis=-1)


def _rotate(vectors, basis):
    return _dot(basis[..., None, :, :], vectors[..., None, :])


def _features(verts, hull, features, axis, edge, pair, face, owner, witness, support):
    required = np.where(edge[..., None], hull.edge[pair], support[..., None])
    on_face = (features.face[..., None] == required[..., None, None, :]).any(-2).all(-1)
    on_edge = (features.edge[..., None] == required[..., None, None, :]).any(-2).all(-1)
    if features.directed:
        on_edge &= edge[..., None] | (features.edge[:, 0] == support[..., None])
    face_feature = owner & ~edge
    polygons = verts[..., features.face, :]
    sides = np.roll(polygons, -1, axis=-2) - polygons
    inside = (_dot(np.cross(sides, witness[..., None, None, :] - polygons), axis[..., None, None, :]) <= 1e-15).all(-1)
    subfaces = features.subface[face]
    on_face = np.where(face_feature[..., None], subfaces & (inside | (subfaces.sum(-1, keepdims=True) == 1)), on_face)
    return on_face, on_edge & ~face_feature[..., None]


def _aligned_edge(edges, eligible, normals, faces, direction):
    delta = edges[..., 1, :] - edges[..., 0, :]
    length = np.linalg.norm(delta, axis=-1)[..., None, :]
    cosine = abs(normals @ delta.swapaxes(-1, -2)) / np.where(length > 0, length, 1)
    match = (cosine < _EDGE_TOL) & eligible[..., None, :] & faces[..., :, None]
    match &= (_dot(normals, direction[..., None, :]) > 1e-15)[..., :, None]
    flat = match.reshape(match.shape[:-2] + (-1,))
    index = flat.argmax(-1)
    return flat.any(-1), index // edges.shape[-3], index % edges.shape[-3]


def _points(verts, indices):
    return np.take_along_axis(verts, indices[..., None], axis=-2)


def _reduce(poly, valid, edge, ends):
    """C's cyclic hull4 area search for faces, or the two extreme points of an edge."""
    order = np.argsort(~valid, axis=-1, kind='stable')
    count = np.maximum(valid.sum(-1), 1)
    packed = _points(poly, order)
    indices = np.broadcast_to(np.arange(4), count.shape + (4,)).copy()
    best = indices.copy()

    def area(ids):
        first, second, third, fourth = np.moveaxis(_points(packed, ids), -2, 0)
        cross = np.cross(third - first, fourth - second)
        return .5 * np.sqrt(_dot(cross, cross))

    largest = area(indices)
    for anchor in range(poly.shape[-2]):
        active = (count > 4) & (count > anchor)
        if not active.any():
            break
        indices[..., 0] = anchor
        while active.any():
            for axis in (3, 2, 1):
                advancing = active
                while advancing.any():
                    trial = indices.copy()
                    trial[..., axis] = (trial[..., axis] + 1) % count
                    value = area(trial)
                    advancing = advancing & (value > largest)
                    indices = np.where(advancing[..., None], trial, indices)
                    best = np.where(advancing[..., None], trial, best)
                    largest = np.where(advancing, value, largest)
                    if axis == 3:
                        active = advancing
                        break
        tied = indices[..., 1] == anchor
        for axis in (1, 2, 3):
            tied &= indices[..., axis] == indices[..., axis - 1]
            indices[..., axis] = np.where(tied, (indices[..., axis] + 1) % count, indices[..., axis])
    selected = np.take_along_axis(order, best, -1)
    prune = edge & (count > 2) & (count <= 4)
    if prune.any():
        left, right = np.triu_indices(4, 1)
        delta = packed[..., left, :] - packed[..., right, :]
        pair = np.where(right < count[..., None], _dot(delta, delta), -1).argmax(-1)
        for slot, indices in enumerate((left, right)):
            selected[..., slot] = np.where(prune, np.take_along_axis(order, indices[pair][..., None], -1)[..., 0],
                                           selected[..., slot])
    return selected


def _polygon_clip(ref, incident, ref_mask, count, normal):
    """Clip the incident polygon against each oriented side of the reference face."""
    width = ref.shape[-2]
    slots = np.arange(2 * width + 2)
    poly = incident[..., np.minimum(slots, width - 1), :]
    for side in range(width):
        start = ref[..., side, :]
        end = np.where(ref_mask[..., (side + 1) % width, None], ref[..., (side + 1) % width, :], ref[..., 0, :])
        plane = np.cross(end - start, (start + normal) - start)
        length = np.sqrt(_dot(plane, plane))[..., None]
        plane = np.where(length < _MINVAL, np.array([1, 0, 0], dtype=plane.dtype),
                         plane * (1 / np.maximum(length, _MINVAL)))
        height = _dot(poly - start[..., None, :], plane[..., None, :])
        live = slots < count[..., None]
        next_id = np.where(slots + 1 < count[..., None], slots + 1, 0)
        following = _points(poly, next_id)
        other = np.take_along_axis(height, next_id, -1)
        inside = other > -_MINVAL
        crosses = ((height > -_MINVAL) != inside) & (height != other)
        fraction = np.where(crosses, height, 0) / np.where(crosses, height - other, 1)
        crosses &= (fraction >= 0) & (fraction <= 1)
        intersection = poly + np.where(crosses, fraction, 0)[..., None] * (following - poly)
        valid = live[..., None] & np.stack((crosses, inside), -1)
        values = np.stack((intersection, following), -2).reshape(poly.shape[:-2] + (-1, 3))
        valid = valid.reshape(values.shape[:-1])
        order = np.argsort(~valid, axis=-1, kind='stable')[..., :len(slots)]
        active = ref_mask[..., side]
        poly = np.where(active[..., None, None], _points(values, order), poly)
        count = np.where(active, valid.sum(-1), count)
    return poly, slots < count[..., None]


def _support(vertices, search, basis, direction, previous):
    local = _dot(basis.swapaxes(-1, -2), direction[..., None, :])
    if search is None:
        return (local >= 0) @ np.array([4, 2, 1])
    order, neighbors, extrema = search
    scores = _dot(vertices, local[..., None, :])
    if neighbors is not None:
        cell = np.where(local > .4, 2, np.where(local < -.4, 0, 1))
        best = extrema[cell @ np.array([9, 3, 1])]
        if previous is not None:
            cached = np.take_along_axis(scores, previous[..., None], -1)
            best = np.where(cached[..., 0] >= np.take_along_axis(scores, best[..., None], -1)[..., 0], previous, best)
        while True:
            ring = neighbors[best]
            winner = np.take_along_axis(scores, ring, -1).argmax(-1, keepdims=True)
            following = np.take_along_axis(ring, winner, -1)[..., 0]
            if np.array_equal(best, following):
                return best
            best = following
    best = order[scores[..., order].argmax(-1)]
    if previous is not None:
        best = np.where(np.take_along_axis(scores, previous[..., None], -1)[..., 0] == scores.max(-1), previous, best)
    return best


def _simplex(points):
    """Closest boundary point of a separated simplex, with its support indices and weights."""
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    lines = np.array([[2, 3], [1, 3], [0, 3], [1, 2], [0, 2], [0, 1]])
    first, second = np.moveaxis(points[..., lines, :], -2, 0)
    delta = first - second
    length = _dot(delta, delta)
    fraction = np.clip(-_dot(second, delta) / np.where(length > 0, length, 1), 0, 1)
    on_line = second + fraction[..., None] * delta
    line_weights = np.stack((fraction, 1 - fraction, np.zeros_like(fraction)), -1)

    first, second, third = np.moveaxis(points[..., faces, :], -2, 0)
    normal = np.cross(third - second, second - first)
    area = _dot(normal, normal)
    divisor = np.where(area > 0, area, 1)
    on_plane = normal * (_dot(normal, second) / divisor)[..., None]
    outer = np.stack((np.cross(second - on_plane, third - on_plane),
                      np.cross(third - on_plane, first - on_plane),
                      np.cross(first - on_plane, second - on_plane)), -2)
    face_weights = -_dot(outer, normal[..., None, :]) / divisor[..., None]
    inside = (area > 0) & (face_weights > 0).all(-1)
    distances = np.concatenate((_dot(on_line, on_line), np.where(inside, _dot(on_plane, on_plane), np.inf)), -1)
    best = distances.argmin(-1)
    ids = np.concatenate((lines[:, [0, 1, 1]], faces))[best]
    weights = _pick(np.concatenate((line_weights, face_weights), -2), best)
    ids = np.where(weights > 0, ids, np.take_along_axis(ids, weights.argmax(-1)[..., None], -1))
    return _pick(np.concatenate((on_line, on_plane), -2), best), ids, weights


def _closest(hull_a, hull_b, pose_a, pose_b, search_a, search_b, iterations, margin):
    """GJK on uninflated hulls; retain the simplex on each body for manifold clipping."""
    pos_a, basis_a = pose_a
    pos_b, basis_b = pose_b
    verts_a = hull_a.vert @ basis_a.swapaxes(-1, -2) + (pos_a - pos_b)[..., None, :]
    verts_b = hull_b.vert @ basis_b.swapaxes(-1, -2)
    direction = _math.normalize(pos_b - pos_a)
    last_a = _support(hull_a.vert, search_a, basis_a, direction, None)
    last_b = _support(hull_b.vert, search_b, basis_b, -direction, None)
    ids_a, ids_b = (np.repeat(idx[..., None], 3, -1) for idx in (last_a, last_b))
    weights = np.zeros(ids_a.shape, verts_a.dtype)
    weights[..., 0] = 1
    delta = _pick(verts_b, last_b) - _pick(verts_a, last_a)
    discrete64 = delta.dtype == np.float64
    if discrete64:
        length = np.sqrt(_dot(delta, delta))
        active = length >= _MINVAL
    else:
        active = np.ones(last_a.shape, bool)
    for _ in range(iterations - 1):
        direction = _math.normalize(delta)
        last_a = _support(hull_a.vert, search_a, basis_a, direction, last_a)
        last_b = _support(hull_b.vert, search_b, basis_b, -direction, last_b)
        if discrete64:
            support = _pick(verts_b, last_b) - _pick(verts_a, last_a)
            active &= _dot(delta, delta - support) >= 0
        else:
            active &= ~((ids_a == last_a[..., None]) & (ids_b == last_b[..., None])).any(-1)
        if not active.any():
            break
        trial_a = np.concatenate((ids_a, last_a[..., None]), -1)
        trial_b = np.concatenate((ids_b, last_b[..., None]), -1)
        trial, index, bary = _simplex(_points(verts_b, trial_b) - _points(verts_a, trial_a))
        trial_dist = _dot(trial, trial)
        if not discrete64:
            previous_dist = _dot(delta, delta)
            active &= trial_dist <= previous_dist
        delta = np.where(active[..., None], trial, delta)
        ids_a = np.where(active[..., None], np.take_along_axis(trial_a, index, -1), ids_a)
        ids_b = np.where(active[..., None], np.take_along_axis(trial_b, index, -1), ids_b)
        weights = np.where(active[..., None], bary, weights)
        if discrete64:
            next_length = np.sqrt(trial_dist)
            active &= (next_length >= _MINVAL) & (np.abs(next_length - length) >= _MINVAL)
            length = next_length
        else:
            active &= trial_dist < previous_dist
    midpoint = ((_points(verts_a, ids_a) + _points(verts_b, ids_b)) * (.5 * weights[..., None])).sum(-2)
    normal, distance = _math.normalize_with_norm(delta)
    minor, middle, major = np.moveaxis(np.sort(np.abs(delta), axis=-1), -1, 0)
    slack = ((margin - major) * (margin + major) - (minor * minor + middle * middle)) / (margin + distance)
    # MuJoCo 4.1.0 engine_collision_gjk.c:inflate and engine_collision_convex.c:mjc_penetration.
    if normal.dtype == np.double:
        shift = (.5 * margin)[..., None] * normal
        witness_a = pos_b + (_points(verts_a, ids_a) * weights[..., None]).sum(-2)
        witness_b = pos_b + (_points(verts_b, ids_b) * weights[..., None]).sum(-2)
        inflated, length = _math.normalize_with_norm((witness_a + shift) - (witness_b - shift))
        normal = np.where(((slack > 0) & (length > 0))[..., None], inflated, normal)
    inverse = basis_b.swapaxes(-1, -2)
    return distance, _dot(inverse, normal[..., None, :]), _dot(inverse, midpoint[..., None, :]), ids_a, ids_b, slack


def _incident(features, indices):
    faces = (features.face[..., None] == indices[..., None, None, :]).any(-2).all(-1)
    edges = (features.edge[..., None] == indices[..., None, None, :]).any(-2).all(-1)
    if features.directed:
        edges &= (indices != indices[..., :1]).any(-1)[..., None] | (features.edge[:, 0] == indices[..., :1])
    return faces, edges


def _dimension(indices):
    return 1 + np.count_nonzero(np.diff(np.sort(indices, axis=-1), axis=-1), axis=-1)


def _penetration_incident(hull, features, indices, opposite, witness, pose):
    """Resolve a spanning support triangle by projecting its EPA witness onto native polygons."""
    faces, edges = _incident(features, indices)
    missing = ~faces.any(-1) & (_dimension(indices) == 3) & (_dimension(opposite) == 1)
    if not missing.any():
        return faces, edges
    origin, basis = pose
    local = _dot(basis[missing].swapaxes(-1, -2), (witness[missing] - origin[missing])[:, None, :])
    scale = np.ptp(hull.vert, axis=0).max()
    tolerance = 16 * np.finfo(hull.vert.dtype).eps * scale
    for members in features.subface[features.subface.sum(-1) > 1]:
        native = features.face[members]
        shared = np.isin(indices[missing], native).all(-1)
        if not shared.any():
            continue
        polygons = hull.vert[native]
        sides = np.roll(polygons, -1, axis=1) - polygons
        planes = np.cross(sides, features.normal[members, None, :])
        distances = _dot(planes, local[shared, None, None, :] - polygons)
        inside = (distances >= -tolerance * np.linalg.norm(planes, axis=-1)).all(-1)
        faces[np.ix_(np.flatnonzero(missing)[shared], members)] = inside
    return faces, edges


def _face_axis(verts_a, verts_b, ids_a, ids_b, witness_axis):
    """Unit normal of EPA's final Minkowski face, in the second body's frame, oriented like witness_axis.

    C's normal is the difference of the two witness points, the projection of the origin onto that face. In exact
    arithmetic it is the face's normal; in float32 the witnesses are world points, so a contact of depth d at
    distance |x| from the origin rounds the difference by about eps32 |x| / d (6e-5 at 2 m and 2 mm), while the
    face's edges span the hulls and fix its normal to about eps32. A face whose corners are collinear keeps
    witness_axis.
    """
    rows = np.arange(len(ids_a))[:, None]
    corners = verts_a[rows, ids_a] - verts_b[ids_b]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    square = _dot(normal, normal)
    usable = square >= 2.**-100
    scale = np.where(_dot(normal, witness_axis) < 0, -1, 1) / np.sqrt(np.where(usable, square, 1))
    return np.where(usable[:, None], normal * scale[:, None].astype(normal.dtype), witness_axis)


def _penetrating_features(hull_a, hull_b, pose_a, pose_b, search_a, search_b, iterations):
    return _penetration(hull_a, hull_b, pose_a, pose_b, search_a, search_b, iterations)[:3]


def _penetration(hull_a, hull_b, pose_a, pose_b, search_a, search_b, iterations):
    """Carry both support indices through GJK/EPA to recover the native mesh polygons."""
    last_a = last_b = None

    def support(direction):
        nonlocal last_a, last_b
        last_a = _support(hull_a.vert, search_a, pose_a[1], direction, last_a)
        last_b = _support(hull_b.vert, search_b, pose_b[1], -direction, last_b)
        point_a = _dot(pose_a[1], hull_a.vert[last_a, None, :]) + pose_a[0]
        point_b = _dot(pose_b[1], hull_b.vert[last_b, None, :]) + pose_b[0]
        ids = np.stack((last_a, last_b), axis=-1).astype(direction.dtype)
        return np.concatenate((point_a - point_b, point_a, point_b, ids), axis=-1)

    simplex, count, live = _native_cylinder_pair._gjk(support, pose_a[0] - pose_b[0], _MINVAL, iterations)
    tolerance = 1e-7 if simplex.dtype == np.float32 else _MINVAL
    hit, first, second, depth, ids = _native_cylinder_pair._epa(support, simplex, count, live, tolerance, iterations)
    return hit, ids[..., 0].astype(int), ids[..., 1].astype(int), first, second, depth


def _collide(pose_a, pose_b, hull_a, hull_b, features_a, features_b, margin, model, first, second):
    """Return world contacts for model geoms, or prism-local witnesses for a model-less hfield query."""
    inverse = pose_b[1].swapaxes(-1, -2)
    offset = (inverse @ (pose_a[0] - pose_b[0])[..., None])[..., 0]
    rotation = inverse @ pose_a[1]
    trans = rotation.swapaxes(-1, -2)
    verts = hull_a.vert @ trans + offset[..., None, :]
    normals = hull_a.face_normal @ trans
    edges = verts[..., hull_a.edge, :]
    other_edges = hull_b.vert[hull_b.edge]
    adjacent = hull_a.edge_face_normal @ trans[..., None, :, :]
    axis, overlap, pair, edge_dist, edge_axis, separated = _convex_sat.sat_gaussmap(
        offset, hull_a.face, hull_b.face, verts, hull_b.vert, normals, hull_b.face_normal,
        edges, other_edges, adjacent, hull_b.edge_face_normal)

    verts_b = np.broadcast_to(hull_b.vert, offset.shape[:-1] + hull_b.vert.shape)
    normals_b = hull_b.face_normal
    if separated.any():
        axes = np.concatenate((normals, np.broadcast_to(-normals_b, offset.shape[:-1] + normals_b.shape)), axis=-2)
        gap = (axes @ verts_b.swapaxes(-1, -2)).min(-1) - (axes @ verts.swapaxes(-1, -2)).max(-1)
        axis = np.where(separated[..., None], _pick(axes, gap.argmax(-1)), axis)
        overlap = np.where(separated, -gap.max(-1), overlap)
    face_a = _dot(normals, axis[..., None, :]).argmax(-1)
    face_b = _dot(normals_b, -axis[..., None, :]).argmax(-1)
    owner = (_pick(normals, face_a) == axis).all(-1)
    edge = edge_dist > -overlap
    depth = np.where(edge, edge_dist, -overlap)
    axis = np.where(edge[..., None], edge_axis, axis)
    support_a = _dot(verts, axis[..., None, :]).argmax(-1)
    support_b = _dot(verts_b, -axis[..., None, :]).argmax(-1)
    vertex_a, vertex_b = _pick(verts, support_a), _pick(verts_b, support_b)
    end_a = np.take_along_axis(verts, hull_a.edge[pair[..., 0]][..., None], axis=-2)
    end_b = other_edges[pair[..., 1]]
    near_a, near_b = _math.closest_segment_to_segment_points(
        end_a[..., 0, :], end_a[..., 1, :], end_b[..., 0, :], end_b[..., 1, :])
    single = np.where(owner[..., None], vertex_b - .5 * depth[..., None] * axis,
                      vertex_a + .5 * depth[..., None] * axis)
    single = np.where(edge[..., None], .5 * (near_a + near_b), single)
    refine = (margin > 0) & (depth > 0)
    slack = margin - depth
    if refine.any():
        depth[refine], axis[refine], single[refine], ids_a, ids_b, slack[refine] = _closest(
            hull_a, hull_b, tuple(array[refine] for array in pose_a), tuple(array[refine] for array in pose_b),
            _support_search(model, first), _support_search(model, second), model.opt.ccd_iterations,
            np.broadcast_to(margin, depth.shape)[refine])
    inside = slack > 0
    outside = np.where(refine, ~inside, depth > margin)
    empty = np.maximum(1, margin)[..., None]
    if features_a is None or features_b is None or outside.all():
        dist = np.where(np.arange(4) == 0, depth[..., None], empty)
        shape = dist.shape + (3,)
        valid = inside[..., None] & (np.arange(4) == 0)
        points, directions = single[..., None, :], axis[..., None, :]
        if model is not None:
            points = _rotate(points, pose_b[1]) + pose_b[0][..., None, :]
            directions = _rotate(directions, pose_b[1])
        return dist, np.broadcast_to(points, shape), np.broadcast_to(directions, shape), valid
    adj_a, eligible_a = _features(verts, hull_a, features_a, axis, edge, pair[..., 0], face_a, owner, single, support_a)
    adj_b, eligible_b = _features(verts_b, hull_b, features_b, -axis, edge, pair[..., 1], face_b, ~owner,
                                  single, support_b)
    prefer_b = np.zeros_like(refine)
    start_a, start_b = support_a.copy(), support_b.copy()
    penetrating = (model is not None) & (depth < 0) & (margin == 0)
    if penetrating.any():
        hit, tri_a, tri_b, first_point, second_point, penetration = _penetration(
            hull_a, hull_b, tuple(array[penetrating] for array in pose_a),
            tuple(array[penetrating] for array in pose_b),
            _support_search(model, first), _support_search(model, second), model.opt.ccd_iterations)
        penetrating[penetrating] = hit
        basis = inverse[penetrating]
        midpoint = (first_point[hit] + second_point[hit]) * .5
        single[penetrating] = _dot(basis, (midpoint - pose_b[0][penetrating])[:, None, :])
        witness_axis = _dot(basis, _math.normalize(first_point[hit] - second_point[hit])[:, None, :])
        axis[penetrating] = _face_axis(verts[penetrating], hull_b.vert, tri_a[hit], tri_b[hit], witness_axis)
        depth[penetrating] = -penetration[hit]
        slack[penetrating] = penetration[hit]
        adj_a[penetrating], eligible_a[penetrating] = _penetration_incident(
            hull_a, features_a, tri_a[hit], tri_b[hit], first_point[hit],
            (pose_a[0][penetrating], pose_a[1][penetrating]))
        adj_b[penetrating], eligible_b[penetrating] = _penetration_incident(
            hull_b, features_b, tri_b[hit], tri_a[hit], second_point[hit],
            (pose_b[0][penetrating], pose_b[1][penetrating]))
        prefer_b[penetrating] = _dimension(tri_b[hit]) < _dimension(tri_a[hit])
        start_a[penetrating], start_b[penetrating] = tri_a[hit, 0], tri_b[hit, 0]
    if refine.any():
        adj_a[refine], eligible_a[refine] = _incident(features_a, ids_a)
        adj_b[refine], eligible_b[refine] = _incident(features_b, ids_b)
        prefer_b[refine] = _dimension(ids_b) < _dimension(ids_a)
        start_a[refine], start_b[refine] = ids_a[:, 0], ids_b[:, 0]
    return _multicontact(verts, verts_b, features_a, features_b, features_a.normal @ trans, features_b.normal,
                         adj_a, adj_b, eligible_a, eligible_b, depth, axis, single, margin, outside,
                         refine | penetrating, prefer_b, slack, pose_a, pose_b, hull_a.vert, hull_b.vert,
                         start_a, start_b)


def _multicontact(verts, verts_b, features_a, features_b, normals, normals_b, adj_a, adj_b,
                  eligible_a, eligible_b, depth, axis, single, margin, outside, has_simplex, prefer_b, slack,
                  pose_a, pose_b, local_a, local_b, start_a, start_b):
    world_a = _rotate(features_a.normal, pose_a[1])
    world_b = _rotate(normals_b, pose_b[1])
    cosines = _dot(world_a[..., :, None, :], world_b[..., None, :, :])
    facing_a = _dot(normals, axis[..., None, :]) > _EDGE_TOL
    facing_b = _dot(normals_b, -axis[..., None, :]) > _EDGE_TOL
    cosines = np.where((adj_a & facing_a)[..., :, None] & (adj_b & facing_b)[..., None, :], cosines, 1)
    cosines = cosines.reshape(depth.shape + (-1,))
    face_face = cosines.min(-1) < -_FACE_TOL
    index = cosines.argmin(-1)
    direction = axis * np.where(has_simplex, np.maximum(slack, 0), 1)[..., None]
    edge_a, ref_b, id_a = _aligned_edge(verts[..., features_a.edge, :], eligible_a, normals_b, adj_b, -direction)
    edge_b, ref_a, id_b = _aligned_edge(verts_b[..., features_b.edge, :], eligible_b, normals, adj_a, direction)
    edge_a &= ~face_face & ~(prefer_b & edge_b)
    edge_b &= ~face_face & ~edge_a
    face_a = np.where(edge_b, ref_a, index // len(normals_b))
    face_b = np.where(edge_a, ref_b, index % len(normals_b))
    normal_a = _pick(world_a, face_a)
    normal_b = _pick(world_b, face_b)
    norm = np.where(edge_a[..., None], normal_b, normal_a)
    direction = np.where(edge_b[..., None], normal_a, -normal_b)
    slots = np.arange(max(features_a.face.shape[1], features_b.face.shape[1]))
    count_a, count_b = features_a.count[face_a], features_b.count[face_b]

    def world(local, pose, indices):
        return _rotate(local[indices], pose[1]) + pose[0][..., None, :]

    poly_a = world(local_a, pose_a, features_a.face[face_a[..., None], np.minimum(slots, count_a[..., None] - 1)])
    poly_b = world(local_b, pose_b, features_b.face[face_b[..., None], np.minimum(slots, count_b[..., None] - 1)])
    ref = np.where(edge_a[..., None, None], poly_b, poly_a)
    subject = np.where(edge_a[..., None, None], poly_a, poly_b)
    ends = np.where(edge_a[..., None, None], world(local_a, pose_a, features_a.edge[id_a]),
                    world(local_b, pose_b, features_b.edge[id_b]))
    reverse = np.where(edge_a, features_a.edge[id_a][..., 1] == start_a, features_b.edge[id_b][..., 1] == start_b)
    ends = np.where((has_simplex & reverse)[..., None, None], ends[..., ::-1, :], ends)
    has_edge = edge_a | edge_b
    subject[..., :2, :] = np.where(has_edge[..., None, None], ends, subject[..., :2, :])
    poly, valid = _polygon_clip(ref, subject, slots < np.where(edge_a, count_b, count_a)[..., None],
                                np.where(has_edge, 2, count_b), norm)
    height = _dot(poly - ref[..., :1, :], norm[..., None, :])
    valid &= (height <= margin[..., None]) & (~outside & (face_face | has_edge))[..., None]
    witness = poly - height[..., None] * norm[..., None, :]
    dist = height * np.abs(_dot(norm, direction))[..., None]
    half_dist = np.where(edge_a[..., None], -.5 * dist, .5 * dist)
    pos = witness + half_dist[..., None] * direction[..., None, :]
    indices = _reduce(poly, valid, has_edge, ends)
    pos = _points(pos, indices)
    dist = np.take_along_axis(dist, indices, -1)
    keep = np.take_along_axis(valid, indices, -1)
    count = valid.sum(-1, keepdims=True)
    keep &= np.arange(4) < np.where(has_edge[..., None] & (count <= 4), np.minimum(count, 2), count)
    replace = valid.any(-1)
    detected = keep & (dist < margin[..., None])
    detected[..., 0] = np.where(replace, detected[..., 0], slack > 0)
    empty = np.maximum(1, margin)[..., None]
    dist = np.where(keep, dist, empty)
    dist[..., 0] = np.where(replace, dist[..., 0], depth)
    single = _dot(pose_b[1], single[..., None, :]) + pose_b[0]
    axis = _dot(pose_b[1], axis[..., None, :])
    pos[..., 0, :] = np.where(replace[..., None], pos[..., 0, :], single)
    pos[..., 1:, :] = np.where(outside[..., None, None], single[..., None, :], pos[..., 1:, :])
    return dist, pos, np.broadcast_to(np.where(replace[..., None], direction, axis)[..., None, :], pos.shape), detected


def _support_search(model, geom):
    asset = model.geom_dataid[geom]
    if asset < 0:
        return None

    def build():
        graph = model.mesh_graph[model.mesh_graphadr[asset]:]
        count, nface = graph[:2]
        if model.mesh_vertnum[asset] < 10:
            return np.argsort(graph[2 + count:2 + 2 * count]), None, None
        offsets = graph[2:2 + count]
        degree = np.diff(offsets, append=count + 3 * nface) - 1
        slot = np.arange(degree.max())
        edges = graph[2 + 2 * count:][offsets[:, None] + np.minimum(slot, degree[:, None])]
        vertex = np.arange(count)[:, None]
        neighbors = np.concatenate((vertex, np.where(slot < degree[:, None], edges, vertex)), axis=-1)
        return None, neighbors, model.mesh_extrema.reshape(-1, 27)[asset]

    return model.cache((BINDING.segment, 'support', asset), build)


def candidates_with_validity(m, d):
    """Return updated Data and (slot indices, per-environment detection mask) groups for compact."""
    groups = tables(m.cast(d.dtype))
    if not groups:
        return d, ()
    validity = []
    dist, pos, frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for first, second, slots, *geometry in groups:
        origin, basis = d.geom_xpos[:, second], d.geom_xmat[:, second]
        pose = d.geom_xpos[:, first], d.geom_xmat[:, first]
        dist[:, slots], points, normals, detected = _collide(pose, (origin, basis), *geometry, m, first[0], second[0])
        validity.append((slots, detected))
        pos[:, slots] = points
        frame[:, slots] = _math.make_frame(normals)
    return d.replace(cand_dist=dist, cand_pos=pos, cand_frame=frame), tuple(validity)


def candidates(m, d):
    return candidates_with_validity(m, d)[0]


def run(m, d):
    model = m.cast(d.dtype)
    result, validity = candidates_with_validity(model, d)
    return d if result is d else _contact_compact.compact(model, result, validity=validity)
