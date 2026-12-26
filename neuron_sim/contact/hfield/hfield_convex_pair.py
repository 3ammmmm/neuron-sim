# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched prism SAT; batched witness recovery.
"""Pair-local, zero-margin contacts between an HField and a Convex table."""

from itertools import combinations

import numpy as np

from neuron_sim.contact.core.mesh import _hull
from neuron_sim.contact.convex_ccd.convex.reference import clip_edge_to_planes
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.reference import _collide
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_convex_pair",
    summary="Pair-local zero-margin contacts between a height field and a convex hull, one record per prism.",
    reference=("contacts",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

_FACES = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [3, 2, 1]])
_BIPYRAMID = np.array([[3, 0, 1], [3, 2, 0], [3, 1, 2], [4, 1, 0], [4, 0, 2], [4, 2, 1],
                       [0, 1, 2], [0, 3, 4], [1, 3, 4], [2, 3, 4]])


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _triangle(triangle):
    first, second, third = np.moveaxis(triangle, -2, 0)
    cross = np.cross(third - second, second - first)
    squared = _dot(cross, cross)
    safe = np.where(squared > 0, squared, 1)
    projection = cross * (_dot(cross, second) / safe)[..., None]
    weights = _dot(np.cross(np.roll(triangle, -1, axis=-2) - projection[..., None, :],
                            np.roll(triangle, 1, axis=-2) - projection[..., None, :]), -cross[..., None, :])
    return projection, weights / safe[..., None], squared > 0


def _seed(support, direction, limit):
    """Build GJK's origin-enclosing simplex, preserving support-pair order."""
    batch = np.arange(len(direction))
    simplex = np.repeat(support(direction)[:, None], 4, axis=1)
    count = np.ones(len(batch), int)
    dimension = np.zeros(len(batch), int)
    slots = np.arange(4)
    for _ in range(limit):
        delta = simplex[:, :, 0] - simplex[:, :, 1]
        eligible = slots < count[:, None]
        best = np.where(eligible, _dot(delta, delta), np.inf).argmin(-1)
        keep = slots == best[:, None]
        closest = delta[batch, best]
        distance = _dot(closest, closest)
        for start, end in combinations(range(4), 2):
            edge = delta[:, end] - delta[:, start]
            squared = _dot(edge, edge)
            fraction = _dot(delta[:, end], edge) / np.where(squared > 0, squared, 1)
            point = delta[:, end] - fraction[:, None] * edge
            better = eligible[:, end] & (fraction > 0) & (fraction < 1) & (_dot(point, point) < distance)
            keep = np.where(better[:, None], (slots == start) | (slots == end), keep)
            closest = np.where(better[:, None], point, closest)
            distance = np.minimum(distance, np.where(better, _dot(point, point), np.inf))
        proj, weights, real = _triangle(delta[:, _FACES])
        costs = np.where(real & (weights > 0).all(-1) & (count[:, None] > _FACES.max(-1)), _dot(proj, proj), np.inf)
        face = costs.argmin(-1)
        better = costs[batch, face] < distance
        keep = np.where(better[:, None], (slots == _FACES[face, :, None]).any(axis=1), keep)
        closest = np.where(better[:, None], proj[batch, face], closest)
        opposite = delta[:, [3, 2, 1, 0]] - proj
        tetra = (count == 4) & real.all(-1) & (_dot(opposite, proj) < 0).all(-1)
        dimension = np.where((dimension == 0) & tetra, 4, dimension)
        length = keep.sum(-1)
        scale = abs(delta).max(axis=(1, 2)) * (4 * np.finfo(delta.dtype).eps)
        boundary = (dimension == 0) & (length >= 2) & (_dot(closest, closest) <= scale**2)
        order = np.argsort(~keep, axis=1, kind='stable')
        reduced = simplex[batch[:, None], order]
        simplex = np.where(boundary[:, None, None, None], reduced, simplex)
        dimension = np.where(boundary, length, dimension)
        next_pair = support(-closest)
        repeated = (eligible & (next_pair[:, None] == simplex).all(axis=(-1, -2))).any(-1)
        active = (dimension == 0) & ~repeated
        if not active.any():
            break
        reduced[batch, length] = next_pair
        simplex = np.where(active[:, None, None, None], reduced, simplex)
        count = np.where(active, length + 1, count)
    return simplex, dimension


def _initial_faces(pairs, dimension, support):
    """Use support poles to enclose a simplex whose affine hull contains the origin."""
    batch = np.arange(len(pairs))
    faces = np.broadcast_to(_FACES, (len(batch), 4, 3))
    if (dimension == 4).all():
        return pairs, faces, np.ones(faces.shape[:2], bool)
    delta = pairs[:, :, 0] - pairs[:, :, 1]
    edge = delta[:, 1] - delta[:, 0]
    normal = np.cross(edge, delta[:, 2] - delta[:, 0])
    extended = np.stack((*np.moveaxis(pairs[:, :3], 1, 0), support(normal), support(-normal)), axis=1)
    if (dimension == 2).any():
        axis = edge / np.maximum(np.linalg.norm(edge, axis=-1, keepdims=True), np.finfo(edge.dtype).tiny)
        radial = np.cross(np.eye(3, dtype=edge.dtype)[abs(edge).argmin(-1)], edge)
        tangent = np.sqrt(edge.dtype.type(.75)) * np.cross(axis, radial)
        ring = [support(radial), support(-.5 * radial + tangent), support(-.5 * radial - tangent)]
        segment = np.stack((*ring, pairs[:, 0], pairs[:, 1]), axis=1)
        extended = np.where((dimension == 2)[:, None, None, None], segment, extended)
    pairs = np.where((dimension == 4)[:, None, None, None], pairs[:, [0, 1, 2, 3, 3]], extended)
    faces = np.where((dimension == 4)[:, None, None], faces[:, np.minimum(np.arange(10), 3)], _BIPYRAMID)
    delta = pairs[:, :, 0] - pairs[:, :, 1]
    first, second, third = np.moveaxis(delta[batch[:, None, None], faces], 2, 0)
    axis = np.cross(second - first, third - first)
    sides = _dot(delta[:, None] - first[:, :, None], axis[:, :, None])
    tol = 8 * np.finfo(delta.dtype).eps * abs(axis).sum(-1) * abs(delta).max(axis=(1, 2))[:, None]
    live = ((sides.min(-1) >= -tol) & (sides.max(-1) > tol)
            | (sides.max(-1) <= tol) & (sides.min(-1) < -tol))
    live &= (dimension[:, None] != 4) | (np.arange(10) < 4)
    return pairs, faces, live


def _expand_faces(faces, live, mapped, visible, closest, vertex):
    """Visit horizon edges depth-first; C fills a removed map slot from its tail."""
    batch = np.arange(len(faces))
    edges = np.stack((faces, np.roll(faces, -1, axis=-1)), axis=-1).reshape(len(batch), -1, 2)
    keys = edges.min(-1) * vertex + edges.max(-1)
    linked = (keys[:, :, None] == keys[:, None, :]) & np.repeat(live, 3, axis=1)[:, None]
    linked &= ~np.eye(edges.shape[1], dtype=bool)
    adjacent = linked.argmax(-1)
    rank = np.where(mapped, np.cumsum(mapped, axis=1) - 1, faces.shape[1])
    count = mapped.sum(-1)
    visited = np.zeros_like(live)
    stack = np.zeros((len(batch), edges.shape[1] + 3), int)
    stack[:, :3] = closest[:, None] * 3 + np.array([2, 1, 0])
    top = np.where(visible[batch, closest], 3, 0)
    horizon = np.zeros_like(edges)
    length = np.zeros(len(batch), int)

    def remove(index, mask):
        slot = rank[batch, index]
        swap = mask & (slot < count)
        tail = rank == (count - 1)[:, None]
        rank[:] = np.where(swap[:, None] & tail, slot[:, None], rank)
        rank[batch, index] = np.where(mask, faces.shape[1], rank[batch, index])
        count[:] -= swap
        visited[batch, index] |= mask

    remove(closest, top > 0)
    while (top > 0).any():
        walking = top > 0
        top -= walking
        edge = stack[batch, top]
        other = adjacent[batch, edge]
        neighbor, side = divmod(other, 3)
        boundary = walking & ~visible[batch, neighbor]
        horizon[batch, length] = edges[batch, edge]
        length += boundary
        descend = walking & visible[batch, neighbor] & ~visited[batch, neighbor]
        remove(neighbor, descend)
        stack[batch, top] = 3 * neighbor + (side + 2) % 3
        stack[batch, top + 1] = 3 * neighbor + (side + 1) % 3
        top += 2 * descend

    order = np.argsort(np.where(live & ~visited, rank, faces.shape[1] + 1), axis=1, kind='stable')
    order = order[:, :(live & ~visited).sum(-1).max()]
    horizon = horizon[:, :length.max()]
    new = np.concatenate((np.full(horizon.shape[:2] + (1,), vertex), horizon), axis=-1)
    added = np.arange(new.shape[1]) < length[:, None]
    return (np.concatenate((faces[batch[:, None], order], new), axis=1),
            np.concatenate(((live & ~visited)[batch[:, None], order], added), axis=1),
            np.concatenate((rank[batch[:, None], order] < faces.shape[1], added), axis=1), new.shape[1])


def _epa(prism, hull, rotation, vertices, offset, depth, position, normal):
    """Interpolate the two witnesses on the closest expanded Minkowski face."""
    batch = np.arange(len(offset))

    def support(direction):
        layer = (direction[:, 2] >= 0).astype(int) * 3
        half = prism[layer[:, None] + np.arange(3)]
        first = layer + _dot(half, direction[:, None]).argmax(-1)
        local = (-direction[:, None, :] @ rotation)[:, 0]
        second = len(hull.vert) - 1 - _dot(hull.vert[::-1], local[:, None]).argmax(-1)
        return np.stack((prism[first], vertices[batch, second]), axis=1)

    limit = min(6 * len(hull.vert), 1000)
    pairs, dimension = _seed(support, offset - prism.mean(axis=0), limit)
    pairs, faces, live = _initial_faces(pairs, dimension, support)
    active = dimension > 0
    lower = np.zeros(len(batch), offset.dtype)
    upper = np.full_like(lower, np.inf)
    mapped, added = live.copy(), 0
    tolerance = 1e-7 if offset.dtype == np.float32 else 1e-15
    for _ in range(limit):
        if not active.any():
            break
        corners = pairs[batch[:, None, None], faces[..., ::-1]]
        proj, weights, real = _triangle(corners[..., 0, :] - corners[..., 1, :])
        squared = _dot(proj, proj)
        if added:
            new = squared[:, -added:]
            mapped[:, -added:] &= (lower[:, None] <= new) & (new <= upper[:, None]**2)
        costs = np.where(mapped & real, squared, np.inf)
        face = costs.argmin(-1)
        lower = costs[batch, face]
        active &= np.isfinite(lower) & (lower > 0) & (lower <= upper**2)
        if not active.any():
            break
        direction = proj[batch, face]
        point = support(direction)
        length = np.sqrt(np.where(active, lower, 1))
        bound = _dot(direction, point[:, 0] - point[:, 1]) / length
        upper = np.minimum(upper, bound)
        visible = _dot(proj, (point[:, 0] - point[:, 1])[:, None]) - squared
        visible = (visible > np.maximum(1e-15, tolerance * np.sqrt(squared))) & live
        witness_face = face
        if offset.dtype == np.float32:
            band = 16 * np.finfo(offset.dtype).eps * length[:, None, None]
            coplanar = (abs(proj - direction[:, None]) <= band).all(-1)
            inside = live & real & coplanar & (weights >= 0).all(-1)
            witness_face = np.where((weights[batch, face] < 0).any(-1) & inside.any(-1), inside.argmax(-1), face)
        witness = (weights[batch, witness_face, :, None] * corners[batch, witness_face].mean(axis=-2)).sum(axis=1)
        depth = np.where(active, -length, depth)
        position = np.where(active[:, None], witness, position)
        normal = np.where(active[:, None], direction / length[:, None], normal)
        active &= (bound - length >= tolerance) & ~(pairs == point[:, None]).all(axis=(-1, -2)).any(-1)
        if not active.any():
            break
        visible[batch, face] = True
        faces, live, mapped, added = _expand_faces(faces, live, mapped, visible & active[:, None], face, pairs.shape[1])
        pairs = np.concatenate((pairs, point[:, None]), axis=1)
    return depth, position, normal


def _prism(hfield, index):
    """Return the (6, 3) vertices of global prism index = 2*(row*ncellcol+col)+tri, bottom three first."""
    heights = hfield.hfield_data
    rows, cols = heights.shape
    size = hfield.hfield_size
    xs = np.arange(cols, dtype=size.dtype) * (2 * size[0] / (cols - 1)) - size[0]
    ys = np.arange(rows, dtype=size.dtype) * (2 * size[1] / (rows - 1)) - size[1]
    cell, tri = divmod(int(index), 2)
    row, col = divmod(cell, cols - 1)
    gc = [col, col + tri, col + 1]
    gr = [row + 1 - tri, row, row + 1]
    top = np.stack((xs[gc], ys[gr], heights[gr, gc] * size[2]), axis=-1)
    bottom = top.copy()
    bottom[:, 2] = -size[3]
    return np.concatenate((bottom, top))


def _prisms(hfield):
    rows, cols = hfield.hfield_data.shape
    for index in range(2 * (rows - 1) * (cols - 1)):
        yield _prism(hfield, index)


def _constrain_witness(point, shift, vertices, normals, hull, piece, valid):
    """After the separating translation, a witness must lie on *both* hulls.

    A tied support vertex on parallel features need not be in their intersection.
    Clip the touching hulls' edges to recover a point inside the shared feature.
    """
    moved = vertices + shift[:, None, :]
    shared = point + .5 * shift
    origins = moved[:, hull.face[:, 0]]
    prism_origins = piece.vert[piece.face[:, 0]]
    tol = 16 * np.finfo(point.dtype).eps * np.maximum(abs(moved).max(axis=(1, 2)), abs(piece.vert).max())
    outside = ((shared[:, None] - origins) * normals).sum(-1).max(-1) > tol
    outside |= ((shared[:, None] - prism_origins) * piece.face_normal).sum(-1).max(-1) > tol
    if not (valid & outside).any():
        return point

    def clipped(edges, origins, normals):
        ends, mask = clip_edge_to_planes(edges[..., 0, :], edges[..., 1, :],
                                         origins[..., None, :, :], normals[..., None, :, :])
        return np.where(mask[..., None], ends.mean(axis=-2), 0).sum(axis=-2), mask.sum(-1)

    first, count_a = clipped(moved[:, hull.edge], prism_origins, piece.face_normal)
    second, count_b = clipped(piece.vert[piece.edge], origins, normals)
    count = count_a + count_b
    center = (first + second) / np.maximum(count, 1)[:, None].astype(point.dtype)
    return np.where((valid & outside & (count > 0))[:, None], center - .5 * shift, point)


def _prism_contact(convex_pose, hfield_pose, hull, piece):
    """Query one virtual prism in the hfield frame, without model geom IDs."""
    depths, points, axes, detected = _collide(
        convex_pose, hfield_pose, hull, piece, features_a=None, features_b=None,
        margin=convex_pose[0].dtype.type(0), model=None, first=None, second=None)
    return depths[:, 0], points[:, 0], axes[:, 0], detected[:, 0]


def contacts(hfield, hull, hfield_xpos, hfield_xmat, convex_xpos, convex_xmat, prisms=None):
    """Return valid, dist, world pos and hfield-to-convex normal for each prism.

    Poses have a leading environment axis. Prism index = 2*(row*ncellcol+col)+tri.
    prisms=None evaluates every prism of the field and column k is prism k. An integer array of prism
    indices evaluates only those prisms and column k is prism prisms[k]; a column holds the same values
    as the matching column of the whole-field call.
    Invalid payloads are unspecified; no contact layout or compaction is involved.
    """
    inverse = hfield_xmat.swapaxes(-1, -2)
    offset = (inverse @ (convex_xpos - hfield_xpos)[..., None])[..., 0]
    rotation = inverse @ convex_xmat
    vertices = hull.vert @ rotation.swapaxes(-1, -2) + offset[:, None, :]
    normals = hull.face_normal @ rotation.swapaxes(-1, -2)
    lower, upper = vertices.min(axis=1), vertices.max(axis=1)
    rows, cols = hfield.hfield_data.shape
    count = 2 * (rows - 1) * (cols - 1)
    if prisms is None:
        columns = enumerate(_prisms(hfield))
        width = count
    else:
        ids = np.asarray(prisms).reshape(-1)
        if ids.size and (ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= count)):
            raise ValueError(f'prism indices must be integers in [0, {count})')
        columns = ((column, _prism(hfield, index)) for column, index in enumerate(ids))
        width = len(ids)
    shape = (len(offset), width)
    valid = np.zeros(shape, bool)
    dist = np.zeros(shape, offset.dtype)
    pos = np.zeros(shape + (3,), offset.dtype)
    normal = np.zeros_like(pos)
    for index, prism in columns:
        possible = ((lower <= prism.max(axis=0)) & (upper >= prism.min(axis=0))).all(axis=-1)
        if not possible.any():
            continue
        piece = _hull(prism, [[2, 1, 0], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]])
        relpos, relmat, verts = offset[possible], rotation[possible], vertices[possible]
        depth, point, axis, hit = _prism_contact(
            (convex_xpos[possible], convex_xmat[possible]), (hfield_xpos[possible], hfield_xmat[possible]), hull, piece)
        direction = -axis
        point = _constrain_witness(point, -depth[:, None] * direction, verts, normals[possible],
                                   hull, piece, hit)
        on_hull, on_piece = _dot(verts, axis[:, None]), _dot(prism, axis[:, None])
        tol = 8 * np.finfo(offset.dtype).eps * np.maximum(abs(verts).max(axis=(1, 2)), abs(prism).max())
        count_a = (on_hull >= on_hull.max(-1, keepdims=True) - tol[:, None]).sum(-1)
        count_b = (on_piece <= on_piece.min(-1, keepdims=True) + tol[:, None]).sum(-1)
        tied = hit & (np.minimum(count_a, count_b) >= 2) & (np.maximum(count_a, count_b) >= 3)
        if tied.any():
            point = point.copy()
            depth[tied], point[tied], direction[tied] = _epa(
                prism, hull, relmat[tied], verts[tied], relpos[tied], depth[tied], point[tied], direction[tied])
        dist[possible, index] = depth
        valid[possible, index] = hit
        pos[possible, index] = (hfield_xmat[possible] @ point[..., None])[..., 0] + hfield_xpos[possible]
        normal[possible, index] = (hfield_xmat[possible] @ direction[..., None])[..., 0]
    return valid, dist, pos, normal
