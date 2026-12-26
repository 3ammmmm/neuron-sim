# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched ellipsoid support; batched EPA map and witnesses.
"""Single pair of ellipsoids, native CCD, zero collision margin."""

from itertools import combinations

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="ellipsoid_ellipsoid_contacts",
    summary="Contact validity, distance, midpoint and frame of one ellipsoid pair by native convex collision at zero margin.",
    reference=("contacts",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _support_offset(size, mat, direction):
    local = size * _dot(mat.swapaxes(1, 2), direction[:, None])
    squared = _dot(local, local)
    tiny = squared < 1e-30
    inverse = 1 / np.sqrt(np.where(tiny, 1, squared))
    point = local * (inverse[:, None] * size)
    return np.where(tiny[:, None], mat[:, :, 0] * size[0], _dot(mat, point[:, None]))


def _plane_weights(origin, edge, side, normal):
    area = _dot(normal, normal)
    denom = np.where(area > 0, area, 1)
    along = _dot(np.cross(side, origin), normal) / denom
    across = _dot(np.cross(origin, edge), normal) / denom
    return np.stack((1 - along - across, along, across), axis=-1)


def _project_plane(first, second, third):
    """Project the origin with projectOriginPlane's ordered choice of vertex."""
    edge, side, last = second - first, third - first, third - second
    normal = np.cross(last, edge)
    squared, offset = _dot(normal, normal), _dot(normal, second)
    for left, right, vertex in ((edge, side, first), (side, last, third)):
        retry = (squared != 0) & ((squared <= 1e-15) | (offset == 0))
        other = np.cross(left, right)
        normal = np.where(retry[:, None], other, normal)
        offset = np.where(retry, _dot(other, vertex), offset)
        squared = _dot(normal, normal)
    return normal * (offset / np.where(squared > 0, squared, 1))[:, None]


def _contact_witness(face, target):
    """Recover the two surface witnesses using triAffineCoord's largest minor."""
    triangle = face[:, :, 0] - face[:, :, 1]
    first, second, third = triangle.transpose(1, 0, 2)
    axis = np.argmax(np.abs(np.cross(second - first, third - first)), axis=1)
    relative = triangle - target[:, None]
    minors = np.cross(np.roll(relative, -1, axis=1), np.roll(relative, -2, axis=1))
    areas = np.take_along_axis(minors, axis[:, None, None], axis=2)[..., 0]
    total = areas.sum(axis=1, keepdims=True)
    weights = areas / np.where(total != 0, total, 1)
    first, second = (face * weights[:, :, None, None]).sum(axis=1).transpose(1, 0, 2)
    return (first + second) * .5, (triangle * weights[:, :, None]).sum(axis=1)


def _closest(vertices, count):
    """Select the closest relative interior among the simplex and its subfaces."""
    env = np.arange(len(count))
    best = np.full(count.shape, np.inf, vertices.dtype)
    point = np.zeros_like(vertices[:, 0])
    used = np.zeros(vertices.shape[:2], bool)
    for dim in (1, 2, 3, 4):
        for ids in combinations(range(4), dim):
            origin = vertices[:, ids[0]]
            valid = count > ids[-1]
            proj = origin
            if dim >= 2:
                edge = vertices[:, ids[1]] - origin
            if dim == 2:
                denom = _dot(edge, edge)
                end = vertices[:, ids[1]]
                ratio = _dot(edge, end) / np.where(denom > 0, denom, 1)
                valid &= (ratio > 0) & (ratio < 1)
                proj = end - ratio[:, None] * edge
            if dim >= 3:
                side = vertices[:, ids[2]] - origin
                normal = np.cross(edge, side)
            if dim == 3:
                denom = _dot(normal, normal)
                valid &= (denom > 0) & (_plane_weights(origin, edge, side, normal) > 0).all(-1)
                proj = _project_plane(origin, vertices[:, ids[1]], vertices[:, ids[2]])
            if dim == 4:
                last = vertices[:, 3] - origin
                det = _dot(normal, last)
                weights = np.stack((_dot(np.cross(side, last), -origin), _dot(np.cross(last, edge), -origin),
                                    _dot(normal, -origin)), -1) / np.where(det != 0, det, 1)[:, None]
                valid &= (det != 0) & (weights > 0).all(-1) & (weights.sum(-1) < 1)
                proj = np.zeros_like(origin)
            dist = _dot(proj, proj)
            take = valid & (dist < best)
            best[take], point[take], used[take] = dist[take], proj[take], False
            used[env[take, None], ids] = True
    return point, used


def _gjk(support, delta, opt):
    env = np.arange(len(delta))
    count = np.zeros(len(env), int)
    points = np.zeros((len(env), 4, 2, 3), delta.dtype)
    closest = np.where((_math.norm(delta) < 1e-15)[:, None], np.eye(3, dtype=delta.dtype)[0], delta)
    active = np.ones(len(env), bool)
    for _ in range(opt.ccd_iterations):
        if not active.any():
            break
        old_norm = _math.norm(closest)
        witness = support(-closest * (1 / np.where(old_norm > 0, old_norm, 1))[:, None])
        vertex = witness[:, 0] - witness[:, 1]
        separated = _dot(closest, vertex) > 0
        count[active & separated] = 0
        active &= ~separated & ((count == 0) | (_dot(closest, closest - vertex) >= 0.5 * opt.ccd_tolerance**2))
        points[active, count[active]] = witness[active]
        count += active
        proj, keep = _closest(points[:, :, 0] - points[:, :, 1], count)
        order = np.argsort(~keep, axis=1, kind='stable')
        points[active] = points[env[:, None], order][active]
        count[active] = keep.sum(-1)[active]
        closest[active] = proj[active]
        length = _math.norm(closest)
        active &= (count < 4) & (length >= np.where(count > 1, opt.ccd_tolerance, 1e-15)) & (
            (count == 1) | (np.abs(length - old_norm) >= 1e-15))
    length = _math.norm(closest)
    final = support(-closest * (1 / np.where(length > 0, length, 1))[:, None])
    separated = (length >= 1e-15) & (_dot(closest, final[:, 0] - final[:, 1]) > 0)
    count[(count < 4) & (separated | (length > opt.ccd_tolerance))] = 0
    return points, count


def _face_distance2(vertices, faces):
    first, second, third = (vertices[:, faces[:, idx]].reshape(-1, 3) for idx in range(3))
    projected = _project_plane(third, second, first)
    return _dot(projected, projected).reshape(len(vertices), len(faces))


def _seed(support, points, count, tolerance, allow_segment=True):
    """Complete segment/triangle simplices and extract the initial boundary triangles."""
    vertices = points[:, :5, 0] - points[:, :5, 1]
    edge = vertices[:, 1] - vertices[:, 0]
    axis = _math.normalize(edge)
    basis = np.eye(3, dtype=edge.dtype)[np.argmin(np.abs(edge), axis=-1)]
    radial = np.cross(basis, edge)
    rotation = 1.5 * (axis[:, :, None] * axis[:, None, :]) - .5 * np.eye(3, dtype=edge.dtype)
    rotation += .86602540378 * np.cross(axis[:, None, :], np.eye(3, dtype=edge.dtype)).swapaxes(1, 2)
    pole = _math.normalize(np.cross(edge, vertices[:, 2] - vertices[:, 0]))
    for idx in (2, 3, 4):
        direction = np.where((count == 2)[:, None], _math.normalize(radial), pole if idx == 3 else -pole)
        add = (count == 2) | ((count == 3) & (idx >= 3))
        points[add, idx] = support(direction)[add]
        radial = _dot(rotation, radial[:, None])
    vertices = points[:, :5, 0] - points[:, :5, 1]

    def volumes(triangle):
        relative = triangle - vertices[:, :1]
        return _dot(relative, np.cross(np.roll(relative, -1, axis=1), edge[:, None]))

    def encloses(det, tol):
        return (det.min(1) >= tol) | (det.max(1) <= -tol)

    det = volumes(vertices[:, 2:5])
    tol = 1e-15 * _dot(edge, edge) * _math.norm(edge)
    retry = (count == 2) & ~encloses(det, tol)
    segment = count == 2
    if retry.any():
        rows = np.arange(len(count))
        order = 2 + (det.argmin(1)[:, None] + np.arange(3)) % 3
        triangle = vertices[rows[:, None], order]
        side = triangle[:, 1] - triangle[:, 0]
        sign = np.where(_dot(triangle[:, 2] - vertices[:, 0], edge) >= .5 * _dot(edge, edge), .001, -.001)
        direction = np.cross(side, edge) + (sign * _math.norm(side))[:, None] * edge
        candidate = support(_math.normalize(direction))
        for corner in range(3):
            trial = triangle.copy()
            trial[:, corner] = candidate[:, 0] - candidate[:, 1]
            use = retry & encloses(volumes(trial), tol)
            points[use, order[use, corner]] = candidate[use]
            vertices[use, order[use, corner]] = trial[use, corner]
            retry &= ~use
        segment &= encloses(volumes(vertices[:, 2:5]), 0.)
    segment_faces = np.array([(0, 2, 3), (0, 4, 2), (0, 3, 4), (1, 3, 2), (1, 2, 4), (1, 4, 3)])
    hexa_faces = np.array([(3, 0, 1), (3, 2, 0), (3, 1, 2), (4, 1, 0), (4, 0, 2), (4, 2, 1)])
    tetra_faces = np.array([(0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1)])
    degenerate = np.zeros((len(count), len(segment_faces)), bool)
    degenerate[count == 2] = _face_distance2(vertices[count == 2], segment_faces) < 1e-30
    to_triangle = (count == 2) & degenerate.any(1)
    if to_triangle.any():
        rows = np.flatnonzero(to_triangle)
        edges = np.array([[2, 3], [4, 2], [3, 4]])[degenerate[rows].argmax(1) % 3]
        choices, areas, distances = [], [], []
        for endpoint in (0, 1):
            ids = np.column_stack((np.full(len(rows), endpoint), edges[:, ::1 if endpoint == 0 else -1]))
            choices.append(ids)
            tri = vertices[rows[:, None], ids]
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            areas.append(_dot(normal, normal))
            padded = np.concatenate((tri, tri[:, :1]), axis=1)
            projection, _ = _closest(padded, np.full(len(rows), 3))
            distances.append(_dot(projection, projection))
        use_second = np.where((areas[0] < 1e-15) != (areas[1] < 1e-15), areas[0] < 1e-15,
                              distances[1] < distances[0])
        ids = np.where(use_second[:, None], choices[1], choices[0])
        points[rows, :3] = points[rows[:, None], ids]
        vertices[rows, :3] = vertices[rows[:, None], ids]
        pole = _math.normalize(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]))
        for idx, direction in ((3, pole), (4, -pole)):
            points[rows, idx] = support(direction)[rows]
            vertices[rows, idx] = points[rows, idx, 0] - points[rows, idx, 1]
        segment &= ~to_triangle
    normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    magnitude = _math.norm(normal)
    triangle = ((count == 3) | to_triangle) & (magnitude >= 1e-15)
    for idx, axis in ((3, normal), (4, -normal)):
        triangle &= _dot(axis, vertices[:, idx] - vertices[:, 0]) >= 1e-15 * magnitude
    rows = np.flatnonzero(segment)
    owners, faces = [np.repeat(rows, 6)], [np.tile(segment_faces, (len(rows), 1))]
    indices = np.tile(np.arange(5), (len(count), 1))
    equator = vertices[:, :3] - vertices[:, 3:4]
    poles = vertices[:, 4:5] - vertices[:, 3:4]
    det = _dot(equator, np.cross(np.roll(equator, -1, axis=1), poles))
    recover = triangle & (det.min(1) < 0) & (det.max(1) > 0)
    for edge_id in range(3):
        following, opposite = (edge_id + 1) % 3, (edge_id + 2) % 3
        swap = recover & (det[:, edge_id] > 0) & (det[:, following] < -1e-15) & (det[:, opposite] < -1e-15)
        indices[swap] = [opposite, 4, 3, edge_id, following]
        recover &= ~swap
    edge_id = np.argmin(det[recover], axis=1)
    indices[recover, 0], indices[recover, 1] = edge_id, (edge_id + 1) % 3
    indices[recover, 2:4] = [3, 4]
    tetra = (count == 4) | recover
    ordered = vertices[np.arange(len(count))[:, None], indices]
    on_face = np.zeros_like(triangle)
    outside = np.zeros_like(triangle)
    for mask, template, opposite in ((triangle & ~recover, hexa_faces, [2, 1, 0, 2, 1, 0]),
                                     (recover, tetra_faces, [3, 2, 1, 0])):
        local = ordered[mask]
        squared = _face_distance2(local, template)
        start, middle, end = (local[:, template[:, idx]] for idx in range(3))
        normal = np.cross(middle - start, end - start)
        origin_side = np.sign(_dot(normal, -start))
        inside_side = np.sign(_dot(normal, local[:, opposite] - start))
        outside[mask] = ((origin_side * inside_side <= 0) & (squared >= tolerance ** 2)).any(1)
        on_face[mask] = (squared < 1e-30).any(1)
    for mask, template in ((triangle & ~recover & ~on_face & ~outside, hexa_faces),
                           (tetra & ~on_face & ~outside, tetra_faces)):
        rows = np.flatnonzero(mask)
        owners.append(np.repeat(rows, len(template)))
        faces.append(indices[rows][:, template].reshape(-1, 3))
    center = np.where(tetra[:, None], ordered[:, :4].sum(1) * .25, ordered.sum(1) * .2)
    if allow_segment and (on_face & ~to_triangle).any():
        retry = np.zeros_like(count)
        for first, second in ((0, 1), (1, 2), (2, 0)):
            start, end = vertices[:, first], vertices[:, second]
            side = end - start
            square = _dot(side, side)
            closest = end - (_dot(side, end) / np.where(square > 0, square, 1))[:, None] * side
            use = on_face & ~to_triangle & (retry == 0) & (_dot(start, end) < 0) & (_dot(closest, closest) < 1e-30)
            points[use, :2] = points[use][:, [first, second]]
            retry[use] = 2
        if retry.any():
            more, boundary, centers = _seed(support, points, retry, tolerance, allow_segment=False)
            owners.append(more)
            faces.append(boundary)
            center[retry == 2] = centers[retry == 2]
    return np.concatenate(owners), np.concatenate(faces), center


def _expand(owners, faces, mapped, nearest, visible, vertex_id, nenv):
    """Walk the horizon in edge order and swap-delete visible faces from the EPA map."""
    rows = owners[nearest]
    source, dest = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    edge_env = np.repeat(owners, 3)
    forward = np.lexsort((dest, source, edge_env))
    reverse = np.lexsort((source, dest, edge_env))
    opposite = np.empty_like(forward)
    opposite[forward] = reverse
    closed = np.ones(nenv, bool)
    closed[edge_env[(source != dest[opposite]) | (dest != source[opposite])]] = False
    nearest, rows = nearest[closed[rows]], rows[closed[rows]]
    expanding = np.zeros(nenv, bool)
    expanding[rows] = True

    indices = np.flatnonzero(mapped)
    indices = indices[np.argsort(owners[indices], kind='stable')]
    lengths = np.bincount(owners[indices], minlength=nenv)
    start = np.cumsum(lengths) - lengths
    ranks = np.full(len(owners), -1)
    ranks[indices] = np.arange(len(indices)) - start[owners[indices]]
    deleted = np.zeros(len(faces), bool)

    def remove(ids):
        deleted[ids] = True
        ids = ids[ranks[ids] >= 0]
        env = owners[ids]
        lengths[env] -= 1
        last = indices[start[env] + lengths[env]]
        indices[start[env] + ranks[ids]] = last
        ranks[last] = ranks[ids]

    remove(nearest)
    stack = np.zeros((nenv, 3 + 2 * np.bincount(owners).max()), int)
    top = np.zeros(nenv, int)
    stack[rows, :3] = opposite[3 * nearest[:, None] + np.array([2, 1, 0])]
    top[rows] = 3
    boundary = []
    while (top > 0).any():
        rows = np.flatnonzero(top)
        top[rows] -= 1
        entry = stack[rows, top[rows]]
        face = entry // 3
        boundary.append(entry[~deleted[face] & ~visible[face]])
        descend = ~deleted[face] & visible[face]
        face, entry, rows = face[descend], entry[descend], rows[descend]
        remove(face)
        for offset in (2, 1):
            stack[rows, top[rows]] = opposite[3 * face + (entry + offset) % 3]
            top[rows] += 1

    horizon = np.concatenate(boundary) if boundary else np.empty(0, int)
    kept = np.flatnonzero(expanding[owners] & ~deleted)
    kept = kept[np.argsort(ranks[kept], kind='stable')]
    new = np.column_stack((np.full(len(horizon), vertex_id), dest[horizon], source[horizon]))
    return (np.concatenate((owners[kept], edge_env[horizon])), np.concatenate((faces[kept], new)),
            np.concatenate((mapped[kept], np.ones(len(new), bool))), len(kept))


def contacts(size1, size2, pos1, mat1, pos2, mat2, opt):
    """Return (valid, dist, pos, frame); poses are (E,3)/(E,3,3), sizes are (3,).

    Only valid rows describe contacts; frame axes are rows, normal from geom 1 to 2.
    CCD tolerance and iteration cap are shared options, not environment axes.
    """
    size1, size2 = np.asarray(size1, pos1.dtype), np.asarray(size2, pos1.dtype)
    delta = pos2 - pos1

    def support(direction):
        return np.stack((pos1 + _support_offset(size1, mat1, direction),
                         pos2 + _support_offset(size2, mat2, -direction)), axis=1)

    simplex, count = _gjk(support, -delta, opt)
    limit = min(1000, opt.ccd_iterations)
    points = np.zeros((len(count), 5 + limit, 2, 3), dtype=pos1.dtype)
    points[:, :4] = simplex
    owners, faces, center = _seed(support, points, count, opt.ccd_tolerance)
    mapped, retained = np.ones(len(owners), bool), len(owners)
    env = np.arange(len(count))
    depth = np.zeros(len(count), pos1.dtype)
    lower2 = np.zeros_like(depth)
    selected = np.zeros((len(count), 3), dtype=int)
    target, direction = np.zeros_like(pos1), np.zeros_like(pos1)
    upper = np.full_like(depth, np.inf)
    visibility_tol = 1e-7 if pos1.dtype == np.float32 else 1e-15
    for step in range(limit):
        if not len(owners):
            break
        witness = points[owners[:, None], faces]
        triangle = witness[:, :, 0] - witness[:, :, 1]
        first, second, third = triangle.transpose(1, 0, 2)
        projection = _project_plane(third, second, first)
        outward = _dot(projection, first - center[owners]) >= 0
        projection = np.where(outward[:, None], projection, -projection)
        squared = _dot(projection, projection)
        height = np.sqrt(squared)
        normal = projection / np.where(height > 0, height, 1)[:, None]
        new_rows = owners[retained:]
        mapped[retained:] = (squared[retained:] >= lower2[new_rows]) & (squared[retained:] <= upper[new_rows]**2)
        order = np.lexsort((np.where(mapped, squared, np.inf), owners))
        rows, starts = np.unique(owners[order], return_index=True)
        nearest = order[starts]
        usable = mapped[nearest] & (squared[nearest] <= upper[rows]**2) & (height[nearest] > 0)
        rows, nearest = rows[usable], nearest[usable]
        direction[rows], depth[rows] = normal[nearest], height[nearest]
        lower2[rows] = squared[nearest]
        selected[rows] = faces[nearest]
        target[rows] = projection[nearest]
        vertex_id = 5 + step
        new = support(direction)
        points[:, vertex_id] = new
        vertex = new[:, 0] - new[:, 1]
        bound = np.zeros_like(depth)
        bound[rows] = _dot(projection[nearest], vertex[rows]) / height[nearest]
        if step == 0:
            depth[rows[bound[rows] < depth[rows] - opt.ccd_tolerance]] = 0
        upper[rows] = np.minimum(upper[rows], bound[rows])
        expand = bound[rows] - height[nearest] >= opt.ccd_tolerance
        if not expand.any():
            break
        visible = _dot(projection, vertex[owners]) - squared > np.maximum(1e-15, visibility_tol * height)
        owners, faces, mapped, retained = _expand(owners, faces, mapped, nearest[expand], visible, vertex_id, len(env))
    midpoint, difference = _contact_witness(points[env[:, None], selected], target)
    pos = np.where((depth > 0)[:, None], midpoint, 0)
    return depth > 0, -depth, pos, _math.make_frame(difference)
