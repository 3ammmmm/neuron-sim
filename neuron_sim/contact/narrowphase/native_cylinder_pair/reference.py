# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched cylinder support; masked GJK, EPA and clipping.
"""Native CCD for an isolated cylinder pair (no libccd perturbations)."""

from itertools import combinations

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _div(num, den):
    return num / np.where(den != 0, den, 1)


def _support(center, matrix, size, direction, margin):
    local = _dot(matrix.swapaxes(1, 2), direction[:, None])
    radial = np.linalg.norm(local[:, :2], axis=-1)
    sign = np.where(local[:, 2:] >= 0, 1, -1).astype(center.dtype)
    scale = np.where(radial >= 1e-15, _div(size[:, 0], radial), 0)
    point = np.concatenate((local[:, :2] * scale[:, None], size[:, 1:2] * sign), axis=-1)
    return center + _dot(matrix, point[:, None]) + direction * (np.maximum(margin, 0)[:, None] * .5), sign


def _project_plane(first, second, third):
    edge, side, last = second - first, third - first, third - second
    normal = np.cross(last, edge)
    numer, denom = _dot(normal, second), _dot(normal, normal)
    for origin, left, right in ((first, edge, side), (third, side, last)):
        retry = (denom != 0) & ((numer == 0) | (denom <= 1e-15))
        if not retry.any():
            break
        cross = np.cross(left, right)
        normal = np.where(retry[..., None], cross, normal)
        numer = np.where(retry, _dot(origin, cross), numer)
        denom = np.where(retry, _dot(cross, cross), denom)
    return normal * _div(numer, denom)[..., None]


def _affine(first, second, third, projected):
    axis = np.abs(np.cross(second-first, third-first)).argmax(axis=-1)[..., None]
    rel1, rel2, rel3 = first-projected, second-projected, third-projected
    weights = np.concatenate([np.take_along_axis(np.cross(left, right), axis, axis=-1)
                              for left, right in ((rel2, rel3), (rel3, rel1), (rel1, rel2))], axis=-1)
    return _div(weights, weights.sum(axis=-1, keepdims=True))


def _gjk(support, delta, tolerance, iterations):
    rows = np.arange(len(delta))
    simplex = np.zeros((len(delta), 4, 11), delta.dtype)
    count = np.zeros(len(delta), int)
    live = np.ones(len(delta), bool)
    enclosed = np.zeros_like(live)
    direction = np.where((np.linalg.norm(delta, axis=1) < 1e-15)[:, None],
                         np.array([1, 0, 0], delta.dtype), delta)
    for _ in range(iterations):
        length = np.linalg.norm(direction, axis=1)
        vertex = support(direction * _div(-1, length)[:, None])
        live &= _dot(direction, vertex[:, :3]) <= 0
        live &= (count == 0) | (_dot(direction, direction-vertex[:, :3]) >= .5*tolerance**2)
        if not live.any():
            break
        simplex[rows[live], count[live]] = vertex[live]
        available = count + 1
        best = np.full(len(delta), np.inf, delta.dtype)
        keep = np.zeros(count.shape + (4,), bool)
        closest = np.zeros_like(delta)
        for width in range(1, 5):
            for indices in combinations(range(4), width):
                valid = available > indices[-1]
                if not np.any(live & valid):
                    continue
                points = simplex[:, indices, :3]
                origin = points[:, 0]
                if width == 1:
                    projected = origin
                elif width == 2:
                    edge = points[:, 1] - origin
                    weight = _div(-_dot(edge, origin), _dot(edge, edge))
                    valid &= (weight > 0) & (weight < 1)
                    projected = points[:, 1] - _div(_dot(points[:, 1], edge), _dot(edge, edge))[:, None] * edge
                elif width == 3:
                    triangle = tuple(points.transpose(1, 0, 2))
                    projected = _project_plane(*triangle)
                    weights = _affine(*triangle, projected)
                    valid &= (weights > 0).all(axis=1)
                else:
                    edges = points[:, 1:] - origin[:, None]
                    cofactors = np.cross(np.roll(edges, -1, axis=1), np.roll(edges, -2, axis=1))
                    det = _dot(edges[:, 0], cofactors[:, 0])
                    weights = _div(_dot(cofactors, -origin[:, None]), det[:, None])
                    valid &= (weights > 0).all(axis=1) & (weights.sum(axis=1) < 1)
                    projected = np.zeros_like(delta)
                norm2 = _dot(projected, projected)
                better = valid & (norm2 < best)
                keep[better] = False
                for index in indices:
                    keep[better, index] = True
                closest = np.where(better[:, None], projected, closest)
                best = np.where(better, norm2, best)
        count = np.where(live, keep.sum(axis=1), count)
        ordered = simplex[rows[:, None], np.argsort(~keep, axis=1, stable=True)]
        simplex = np.where(live[:, None, None], ordered, simplex)
        direction = closest
        done = (count == 4) | np.where(count > 1, best < tolerance**2, best < 1e-30)
        check = live & done & (count < 4) & (best >= 1e-30)
        if check.any():
            check &= _dot(closest, support(-_math.normalize(closest))[:, :3]) > 0
        enclosed |= live & done & (count >= 2) & ~check
        live &= ~done
        if not live.any():
            break
    return simplex, count, enclosed


def _volumes(poles, ring):
    vectors = ring - poles[:, :1]
    return _dot(vectors, np.cross(np.roll(vectors, -1, axis=1), poles[:, 1:2] - poles[:, :1]))


def _encloses(volumes, tol):
    return (volumes >= tol).all(axis=1) | (volumes <= -tol).all(axis=1)


def _seed(support, simplex, count):
    rows = np.arange(len(count))
    vertices = np.zeros((len(rows), 5, 11), simplex.dtype)
    vertices[:, :4] = simplex
    diff = simplex[:, 1, :3] - simplex[:, 0, :3]
    axis = _math.normalize(diff)
    perp = np.cross(np.eye(3, dtype=axis.dtype)[np.argmin(abs(diff), axis=1)], diff)
    tri = np.cross(diff, simplex[:, 2, :3] - simplex[:, 0, :3])
    for index in range(2, 5):
        direction = np.where((count == 2)[:, None], perp, tri if index == 3 else -tri)
        replace = (count == 2) | ((count == 3) & (index > 2))
        vertices[replace, index] = support(_math.normalize(direction))[replace]
        perp = -.5 * perp + .86602540378 * np.cross(axis, perp) + 1.5 * _dot(axis, perp)[:, None] * axis

    poles, ring = vertices[:, :2, :3], vertices[:, 2:, :3]
    volume = _volumes(poles, ring)
    tol = 1e-15 * np.linalg.norm(diff, axis=1, keepdims=True)**3
    repair = (count == 2) & ~_encloses(volume, tol)
    if repair.any():
        index = (volume.argmin(axis=1, keepdims=True) + np.arange(3)) % 3
        ordered = ring[rows[:, None], index].copy()
        edge = ordered[:, 1] - ordered[:, 0]
        tilt = np.where(_dot(ordered[:, 2]-poles[:, 0], diff) >= .5*_dot(diff, diff), .001, -.001).astype(diff.dtype)
        direction = np.cross(edge, diff) + (tilt*np.linalg.norm(edge, axis=1))[:, None]*diff
        extra = support(_math.normalize(direction))
        for slot in range(3):
            trial = ordered.copy()
            trial[:, slot] = extra[:, :3]
            use = repair & _encloses(_volumes(poles, trial), tol)
            vertices[rows[use], 2+index[use, slot]] = extra[use]
            repair &= ~use

    hexa = np.array([[3, 0, 1], [3, 2, 0], [3, 1, 2], [4, 1, 0], [4, 0, 2], [4, 2, 1]])
    tetra = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [3, 2, 1], [0, 0, 0], [0, 0, 0]])
    indices = np.where((count == 2)[:, None], [2, 3, 4, 0, 1], np.arange(5))
    volume = _volumes(vertices[:, 3:, :3], vertices[:, :3, :3])
    repair = (count == 3) & ~_encloses(volume, 0)
    for slot in range(3):
        next1, next2 = (slot+1) % 3, (slot+2) % 3
        swap = repair & (volume[:, slot] > 0) & (volume[:, next1] < -1e-15) & (volume[:, next2] < -1e-15)
        indices[swap] = [next2, 4, 3, slot, next1]
        repair &= ~swap
    outer = volume.argmin(axis=1)
    indices[repair, 0] = outer[repair]
    indices[repair, 1] = (outer[repair]+1) % 3
    indices[repair, 2:4] = [3, 4]
    tetrahedron = repair | (count == 4)
    faces = np.where(tetrahedron[:, None, None], indices[:, tetra], indices[:, hexa])
    valid = ~tetrahedron[:, None] | (np.arange(6) < 4)
    return vertices, faces, valid


def _expand(faces, valid, eligible, nearest, visible, live, new):
    """Visit visible faces in native horizon order; swap-delete them from the face map."""
    batch, width, _ = faces.shape
    rows = np.arange(batch)
    end = np.roll(faces, -1, axis=2)
    keys = np.minimum(faces, end) * (new+1) + np.maximum(faces, end)
    order = np.argsort(np.where(valid[..., None], keys, (new+1)**2).reshape(batch, -1), axis=1)
    paired = np.zeros_like(order)
    paired[rows[:, None], order] = order[:, np.minimum(np.arange(3*width) ^ 1, 3*width-1)]
    deleted = np.zeros_like(valid)
    rank = np.where(eligible, np.cumsum(eligible, axis=1)-1, -1)
    last = eligible.sum(axis=1)-1

    def remove(active, index):
        deleted[rows[active], index[active]] = True
        slot = rank[rows, index]
        mapped = active & (slot >= 0)
        rank[:] = np.where(mapped[:, None] & (rank == last[:, None]), slot[:, None], rank)
        rank[rows[active], index[active]] = -1
        last[:] -= mapped

    remove(live, nearest)
    stack = np.zeros((batch, width+3), int)
    stack[:, :3] = 3*nearest[:, None] + np.arange(2, -1, -1)
    size = np.where(live, 3, 0)
    horizon = np.zeros((batch, 3*width, 3), int)
    count = np.zeros(batch, int)
    while np.any(size):
        active = size > 0
        size -= active
        source = stack[rows, size]
        neighbor, edge = np.divmod(paired[rows, source], 3)
        active &= ~deleted[rows, neighbor]
        expand = active & visible[rows, neighbor]
        border = active & ~expand
        horizon[rows[border], count[border]] = np.stack((np.full_like(edge, new),
            faces[rows, neighbor, (edge+1) % 3], faces[rows, neighbor, edge]), axis=1)[border]
        count += border
        remove(expand, neighbor)
        for step in (2, 1):
            stack[rows[expand], size[expand]] = (3*neighbor + (edge+step) % 3)[expand]
            size += expand
    width_new = count.max(initial=0)
    horizon = horizon[:, :width_new]
    border = np.arange(width_new) < count[:, None]
    new_ranks = np.broadcast_to(width+1+np.arange(width_new), border.shape)
    sort_key = np.concatenate((np.where(rank >= 0, rank, width), new_ranks), axis=1)
    valid = np.concatenate((valid & ~deleted, border), axis=1)
    priority = np.argsort(np.where(valid, sort_key, 2*(width+width_new)+1), axis=1, stable=True)
    order = priority[:, :valid.sum(axis=1).max(initial=1)]
    eligible = np.concatenate((rank >= 0, border), axis=1)[rows[:, None], order]
    return (np.concatenate((faces, horizon), axis=1)[rows[:, None], order], valid[rows[:, None], order],
            eligible, order >= width, count)


def _epa(support, simplex, count, live, tolerance, iterations):
    rows = np.arange(len(count))
    iterations = min(iterations, 1000)
    vertices = np.zeros((len(rows), iterations + 5, 11), simplex.dtype)
    vertices[:, :5], faces, valid = _seed(support, simplex, count)
    witness = np.zeros((len(rows), 3, 11), simplex.dtype)
    hit = np.zeros_like(live)
    projection = np.zeros((len(rows), 3), simplex.dtype)
    upper = np.full(len(rows), np.inf, simplex.dtype)
    center = vertices[:, :4, :3].mean(axis=1)
    center = np.where((count == 4)[:, None], center, vertices[:, :5, :3].mean(axis=1))
    candidates, recent = valid.copy(), np.zeros_like(valid)
    lower = np.zeros(len(rows), simplex.dtype)
    allocated = valid.sum(axis=1)
    for iteration in range(iterations):
        if not live.any():
            break
        points = vertices[rows[:, None, None], faces, :3]
        projected = _project_plane(points[:, :, 2], points[:, :, 1], points[:, :, 0])
        inward = _dot(projected, points[:, :, 0] - center[:, None]) < 0
        projected = np.where(inward[..., None], -projected, projected)
        dist2 = _dot(projected, projected)
        offset = np.sqrt(dist2)
        normals = _div(projected, offset[..., None])
        eligible = candidates & (dist2 > 0) & (~recent | ((dist2 >= lower[:, None]) & (dist2 <= upper[:, None])))
        nearest = np.argmin(np.where(eligible, dist2, np.inf), axis=1)
        depth = offset[rows, nearest]
        live &= eligible.any(axis=1) & (dist2[rows, nearest] <= upper)
        direction = normals[rows, nearest]
        vertex = support(direction)
        bound = _div(_dot(vertex[:, :3], projected[rows, nearest]), depth)
        upper = np.minimum(upper, bound**2)
        if iteration == 0:
            live &= bound >= depth-tolerance
        projection[live] = projected[rows, nearest][live]
        witness[live] = vertices[rows[:, None], faces[rows, nearest]][live]
        hit |= live
        live &= bound - depth >= tolerance
        if not live.any():
            break
        new = iteration + 5
        vertices[:, new] = vertex
        visible = _dot(projected, vertex[:, None, :3]) - dist2 > 1e-15*np.maximum(1, offset)
        faces, valid, candidates, recent, added = _expand(faces, valid, eligible, nearest, visible, live, new)
        allocated += added
        live &= (added >= 3) & (allocated <= 6*iterations)
        lower = dist2[rows, nearest]
    weights = _affine(*witness[:, :, :3].transpose(1, 0, 2), projection)
    first, second = np.split(np.sum(witness[:, :, 3:9] * weights[..., None], axis=1), 2, axis=1)
    return hit, first, second, np.linalg.norm(projection, axis=1), witness[:, :, 9:]


def _cap(center, matrix, size, sign):
    cosine = np.array([1, .923879532511287, .707106781186548, .382683432365090, 0,
                       -.382683432365090, -.707106781186547, -.923879532511287, -1,
                       -.923879532511287, -.707106781186548, -.382683432365090, 0,
                       .382683432365090, .707106781186547, .923879532511287], center.dtype)
    sine = np.array([0, .382683432365090, .707106781186547, .923879532511287, 1,
                     .923879532511287, .707106781186548, .382683432365090, 0,
                     -.382683432365090, -.707106781186547, -.923879532511287, -1,
                     -.923879532511287, -.707106781186548, -.382683432365090], center.dtype)
    return (center[:, None] + (matrix[:, None, :, 0] * (size[:, :1] * cosine)[..., None]
                               - matrix[:, None, :, 1] * (size[:, :1] * sine * sign[:, None])[..., None]
                               + matrix[:, None, :, 2] * (size[:, 1] * sign)[:, None, None]))


def _edge(center, matrix, size, normal):
    axis = matrix[:, :, 2]
    middle = center - size[:, :1] * _math.normalize(normal - _dot(normal, axis)[:, None] * axis)
    half = size[:, 1:2] * axis
    return np.stack((middle - half, middle + half), axis=1)


def _pack(points, keep):
    count = keep.sum(axis=1)
    order = np.argsort(~keep, axis=1, stable=True)[:, :count.max(initial=4)]
    return np.take_along_axis(points, order[..., None], axis=1), count


def _clip(face, normal, polygon, count, margin):
    rows = np.arange(len(count))[:, None]
    for index in range(16):
        plane = np.cross(face[:, (index+1) % 16] - face[:, index],
                         (face[:, index] + normal) - face[:, index])
        length = np.linalg.norm(plane, axis=1, keepdims=True)
        plane = np.where(length < 1e-15, np.array([1, 0, 0], plane.dtype), plane * _div(1, length))
        slots = np.arange(polygon.shape[1])
        after = (slots + 1) % np.maximum(count[:, None], 1)
        following = polygon[rows, after]
        distance = _dot(polygon - face[:, index, None], plane[:, None])
        next_dist = distance[rows, after]
        inside = distance > -1e-15
        next_in = inside[rows, after]
        ratio = _div(distance, distance - next_dist)
        crossing = (inside != next_in) & (ratio >= 0) & (ratio <= 1)
        valid = (slots < count[:, None])[..., None] & np.stack((crossing, next_in), axis=2)
        points = np.stack((polygon + ratio[..., None] * (following - polygon), following), axis=2)
        polygon, count = _pack(points.reshape(len(count), -1, 3), valid.reshape(len(count), -1))
    distance = _dot(polygon - face[:, :1], normal[:, None])
    polygon, count = _pack(polygon, (np.arange(polygon.shape[1]) < count[:, None]) & (distance <= margin[:, None]))
    if not np.any(count > 4):
        return polygon, count
    slots = np.arange(polygon.shape[1])
    previous = (slots - 1) % np.maximum(count[:, None], 1)
    distinct = np.any(polygon != polygon[rows, previous], axis=-1)
    keep = (slots < count[:, None]) & ((count[:, None] <= 4) | distinct)
    keep[:, 0] |= (count > 0) & ~keep.any(axis=1)
    return _pack(polygon, keep)


def _hull4(poly, count):
    rows = np.arange(len(count))[:, None]
    indices = np.broadcast_to(np.arange(4), (len(count), 4)).copy()
    best = indices.copy()

    def area(indices):
        points = poly[rows, indices]
        return np.linalg.norm(np.cross(points[:, 0]-points[:, 2], points[:, 1]-points[:, 3]), axis=1)

    maximum = area(indices)
    for start in range(poly.shape[1]):
        indices[:, 0] = start
        active = (count > 4) & (start < count)
        while active.any():
            for corner in (3, 2, 1):
                advance = active.copy()
                while advance.any():
                    trial = indices.copy()
                    trial[:, corner] = (trial[:, corner]+1) % np.maximum(count, 1)
                    new = area(trial)
                    advance &= new > maximum
                    indices[advance] = best[advance] = trial[advance]
                    maximum[advance] = new[advance]
                    if corner == 3:
                        active = advance
                        break
        bump = indices[:, 1] == start
        for corner in (1, 2, 3):
            if corner > 1:
                bump &= indices[:, corner] == indices[:, corner-1]
            indices[bump, corner] = (indices[bump, corner]+1) % np.maximum(count[bump], 1)
    return poly[rows, best]


def native_cylinder_pair(pos1, mat1, size1, pos2, mat2, size2, *, margin=0,
                         ccd_tolerance=1e-6, ccd_iterations=35, multiccd=True):
    """Return valid, dist, pos and row-wise frame in four slots per broadcast pair.

    Positions are world centers, matrices rotate local axes into world space,
    and the first two size entries are radius and half-length. With multiccd
    disabled only the initial witness is used. Invalid slots are all zero.
    """
    inputs = (pos1, mat1, size1, pos2, mat2, size2, np.asarray(margin, pos1.dtype))
    tails = ((3,), (3, 3), size1.shape[-1:], (3,), (3, 3), size2.shape[-1:], ())
    shape = np.broadcast_shapes(*(arr.shape[:arr.ndim-len(tail)] for arr, tail in zip(inputs, tails, strict=True)))
    pos1, mat1, size1, pos2, mat2, size2, margin = (
        np.broadcast_to(arr, shape+tail).reshape((-1,) + tail) for arr, tail in zip(inputs, tails, strict=True))

    def support(direction):
        first, sign1 = _support(pos1, mat1, size1, direction, margin)
        second, sign2 = _support(pos2, mat2, size2, -direction, margin)
        return np.concatenate((first-second, first, second, sign1, sign2), axis=1)

    simplex, count, hit = _gjk(support, pos1-pos2, ccd_tolerance, ccd_iterations)
    hit, first, second, depth, signs = _epa(support, simplex, count, hit, ccd_tolerance, ccd_iterations)
    normal = _math.normalize(first-second)
    valid = hit[:, None] & (np.arange(4) == 0)
    positions = np.broadcast_to(((first+second)*.5)[:, None], valid.shape + (3,)).copy()
    distance = np.broadcast_to((margin-depth)[:, None], valid.shape).copy()
    normals = np.broadcast_to(normal[:, None], positions.shape).copy()
    if multiccd and hit.any():
        sign1, sign2 = signs[:, 0].T
        norm1, norm2 = sign1[:, None]*mat1[:, :, 2], sign2[:, None]*mat2[:, :, 2]
        cap1, cap2 = np.all(signs == signs[:, :1], axis=1).T
        align = _dot(norm1, norm2)
        face = cap1 & cap2 & (align < -.996) & (_dot(norm1, normal) > .0888) & (_dot(norm2, normal) < -.0888)
        edge1 = ~face & cap2 & (abs(align) < .0888) & (_dot(norm2, normal) < -1e-15)
        edge2 = ~face & ~edge1 & cap1 & (abs(align) < .0888) & (_dot(norm1, normal) > 1e-15)
        selected = hit & (face | edge1 | edge2)
        if selected.any():
            ref = np.where(edge1[:, None, None], _cap(pos2, mat2, size2, sign2), _cap(pos1, mat1, size1, sign1))
            plane = np.where(edge1[:, None], norm2, norm1)
            poly = _cap(pos2, mat2, size2, sign2)
            segment = np.where(edge1[:, None, None], _edge(pos1, mat1, size1, norm2), _edge(pos2, mat2, size2, norm1))
            poly[:, :2] = np.where(face[:, None, None], poly[:, :2], segment)
            poly, count = _clip(ref, plane, poly, np.where(face, 16, 2), margin)
            points = _hull4(poly, count)
            if np.any(~face & (count > 2)):
                delta = poly[:, :, None] - poly[:, None, :]
                present = np.arange(poly.shape[1]) < count[:, None]
                far = np.where(present[:, :, None] & present[:, None, :], _dot(delta, delta), -1)
                indices = np.unravel_index(far.reshape(len(count), -1).argmax(axis=1), far.shape[1:])
                prune = ~face & (count > 2)
                points[prune, :2] = poly[np.arange(len(count))[:, None], np.stack(indices, axis=1)][prune]
                count[prune] = 2
            use = selected & (count > 0)
            direction = np.where(face[:, None], norm2, -plane)
            shift = -_dot(points - ref[:, :1], plane[:, None])[..., None] * plane[:, None]
            depth = _dot(shift, direction[:, None])
            positions[use] = (points + shift - .5 * depth[..., None] * direction[:, None])[use]
            distance[use] = depth[use]
            axis = np.where(edge1[:, None], direction, -direction)
            normals[use] = ((margin[:, None] - depth)[..., None] * axis[:, None])[use]
            valid[use] = np.arange(4) < count[use, None]
            valid[use] &= np.any(valid & (distance < margin[:, None]), axis=1)[use, None]
    valid = valid.reshape(shape + (4,))
    return (valid, np.where(valid, distance.reshape(valid.shape), 0),
            np.where(valid[..., None], positions.reshape(valid.shape+(3,)), 0),
            np.where(valid[..., None, None], _math.make_frame(normals.reshape(valid.shape+(3,))), 0))
