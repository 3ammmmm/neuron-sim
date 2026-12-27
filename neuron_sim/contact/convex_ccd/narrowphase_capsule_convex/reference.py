# Copyright 2023 DeepMind Technologies Limited
# Copyright 2016 Svetoslav Kolev
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_box.c (MuJoCo 4.1.0).
# Changes: batched poses and signed candidates.
"""Signed two-slot capsule contacts with boxes and convex meshes."""

# Box branches ported from MuJoCo src/engine/engine_collision_box.c, batched in NumPy.

import numpy as np

from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex.static import BINDING, EDGE_TOL, tables
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.convex_ccd.convex import reference as _convex
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data, Model

__all__ = ['BINDING', '_capsule_convex', 'candidates', 'run']


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _shift_out(center, axis, length, box):
    """Depth and nearest exit direction of the centerline on the six SAT axes."""
    basis = np.eye(3, dtype=center.dtype)
    cross = np.cross(basis, axis[:, None])
    norm = np.linalg.norm(cross, axis=-1)
    cross /= np.where(norm > 0, norm, 1)[..., None]
    directions = np.concatenate((np.broadcast_to(basis, cross.shape), cross), axis=1)
    projection = _dot(directions, center[:, None])
    depths = (np.sum(abs(directions) * box, axis=-1) + length * abs(_dot(directions, axis[:, None]))
              - abs(projection))
    depths[:, 3:] = np.where(norm < 1e-15, np.inf, depths[:, 3:])
    env = np.arange(len(center))
    best = depths.argmin(axis=-1)
    outward = directions[env, best]
    outward = np.where(projection[env, best, None] < 0, -outward, outward)
    return depths[env, best], outward


def _closest_feature(center, half, length, box):
    """First closest feature in C traversal order, including its clamp classifications."""
    best = np.full(len(center), np.inf, dtype=center.dtype)
    param = np.zeros_like(best)
    edge_param = np.zeros_like(best)
    face = np.full(len(center), -1)
    edge = np.zeros_like(face)
    corner = np.zeros_like(face)
    kind = np.full_like(face, -1)
    for end in (-1, 1):
        point = center + end * half
        outside = abs(point) > box
        delta = point - np.clip(point, -box, box)
        dist = _dot(delta, delta)
        win = (outside.sum(axis=-1) <= 1) & (dist < best)
        best = np.where(win, dist, best)
        param = np.where(win, end, param)
        face = np.where(win, np.where(outside.any(axis=-1), outside.argmax(axis=-1), -1), face)

    for dim in range(3):
        width = box[dim]
        aa, ab, bb = width**2, -width * half[:, dim], length**2
        det = aa * bb - ab * ab
        usable = abs(det) >= 1e-15
        inv = 1 / np.where(usable, det, 1)
        for bits in range(8):
            if bits & (1 << dim):
                continue
            origin = np.where(bits & (1 << np.arange(3)), box, -box)
            origin[dim] = 0
            delta = origin - center
            along_edge, along_cap = -width * delta[:, dim], _dot(half, delta)
            initial = (bb * along_edge - ab * along_cap) * inv
            raw_cap = (aa * along_cap - ab * along_edge) * inv
            edge_t = np.clip(initial, -1, 1)
            raw_cap = np.where(abs(initial) > 1, (along_cap - ab * edge_t) * (1 / bb), raw_cap)
            cap_t = np.clip(raw_cap, -1, 1)
            new_edge = (along_edge - ab * cap_t) * (1 / aa)
            raw_edge = np.where(abs(raw_cap) > 1, new_edge, initial)
            edge_t = np.clip(raw_edge, -1, 1)
            delta -= half * cap_t[:, None]
            delta[:, dim] += width * edge_t
            dist = _dot(delta, delta)
            win = usable & (dist < best - 1e-15)
            best = np.where(win, dist, best)
            param = np.where(win, cap_t, param)
            edge_param = np.where(win, edge_t, edge_param)
            edge = np.where(win, dim, edge)
            side = np.where(initial > 1, 2, np.where(initial < -1, 0, 1))
            side = np.where(raw_edge > 1, 2, np.where(raw_edge < -1, 0, side))
            kind = np.where(win, side, kind)
            corner = np.where(win, bits + ((side == 2).astype(int) << dim), corner)
    return param, face, edge, edge_param, kind, corner


def _second_offset(center, axis, half, box, param, face, edge, edge_param, kind, corner):
    """Offset on the capsule and a separate generation mask: zero is a valid offset."""
    env = np.arange(len(center))
    bits = np.sum((half > 0) * (1 << np.arange(3)), axis=-1)
    relative = bits ^ corner
    face_start = center + param[:, None] * half
    with np.errstate(divide='ignore', invalid='ignore'):
        bounds = (np.stack((box - face_start, -box - face_start)) / half) * -param[:, None]
        bounds = np.where((bounds > 0) & (np.arange(3) != face[:, None]), bounds, 2)
        face_step = -param * np.minimum(2, bounds.min(axis=(0, 2)))
        span = 2 * box / abs(half)
        single = (relative == 1) | (relative == 2) | (relative == 4)
        mask = np.where(single, relative, 7 - relative)
        dim = np.where(mask == 1, 0, np.where(mask == 2, 1, 2))
        along = axis[env, dim]**2 > .5
        direction = np.where(single == along, 1, -1).astype(param.dtype)
        limit = np.where(along, span[env, dim], np.minimum(span[env, (dim + 1) % 3], span[env, (dim + 2) % 3]))
        corner_step = direction * np.minimum(1 - direction * param, limit)

        mask = relative & (7 - (1 << edge))
        left, right = (edge + 1) % 3, (edge + 2) % 3
        other = np.where(abs(axis[env, left]) > abs(axis[env, right]), left, right)
        positive = (mask & (1 << other)) != 0
        direction = np.where(positive, 1, -1).astype(param.dtype)
        remaining = np.where(((bits & (1 << edge)) != 0) == positive, 1 - edge_param, 1 + edge_param)
        limit = box[edge] * remaining / abs(half[env, edge])
        edge_step = direction * np.fmin(np.minimum(1 - direction * param, span[env, other]), limit)
    crossing = (mask == 1) | (mask == 2) | (mask == 4)
    generated = np.where(kind < 0, face >= 0, np.where(kind == 1, crossing, (relative != 0) & (relative != 7)))
    step = np.where(kind < 0, face_step, np.where(kind == 1, edge_step, corner_step))
    return np.where(generated, step, 0), generated


def _capsule_box(cap_pos, cap_mat, size, box_pos, box_mat, box, margin):
    axis = np.vecmat(cap_mat[..., 2], box_mat)
    center = np.vecmat(cap_pos - box_pos, box_mat)
    half = axis * size[1]
    depth, outward = _shift_out(center, axis, size[1], box)
    shift = np.where(depth > 0, depth + size[0], 0)
    offset = shift[:, None] * outward
    center = center + offset
    param, face, edge, edge_param, kind, corner = _closest_feature(center, half, size[1], box)
    second, generated = _second_offset(center, axis, half, box, param, face, edge, edge_param, kind, corner)
    points = center[:, None] + np.stack((param, param + second), axis=-1)[..., None] * half[:, None]
    delta = np.clip(points, -box, box) - points
    length = np.linalg.norm(delta, axis=-1)
    normals = delta / np.where(length > 0, length, 1)[..., None]
    sides = np.stack((abs(-box - points), abs(box - points)), axis=-1).reshape(*points.shape[:-1], 6)
    side = sides.argmin(axis=-1)
    nearest = np.eye(3, dtype=center.dtype)[side // 2] * (1 - 2 * (side % 2))[..., None].astype(center.dtype)
    inside = length <= 1e-15
    normals = np.where(inside[..., None], nearest, normals)
    signed = np.where(inside, -sides.min(axis=-1), length)
    pos = points + .5 * (size[0] + signed)[..., None] * normals - .5 * offset[:, None]
    dist = signed - size[0] - shift[:, None]
    dist[:, 1] = np.where(generated, dist[:, 1], np.maximum(1, margin[1]))
    rot = box_mat.swapaxes(-1, -2)
    return dist, box_pos[:, None] + pos @ rot, normals @ rot


def _capsule_convex(cap_pos, cap_mat, size, convex_pos, convex_mat, hull, includemargin=0):
    """Batched world poses and one static Convex -> two distances, world points and normals.

    The face contact clips the capsule axis to the face; both clipped points are contacts only when the axis lies
    along the face (``EDGE_TOL``), else the deeper one is the only contact, in the first slot."""
    center = np.vecmat(cap_pos - convex_pos, convex_mat)
    half_axis = np.vecmat(cap_mat[..., 2], convex_mat) * size[1]
    start, end = center - half_axis, center + half_axis
    origins = hull.vert[hull.face[:, 0]]
    span = abs(_dot(half_axis[..., None, :], hull.face_normal))
    support = _dot(center[..., None, :] - origins, hull.face_normal) - span
    best = np.argmax(support, axis=-1)
    face, normal = hull.vert[hull.face[best]], hull.face_normal[best]
    prev = np.roll(face, 1, axis=-2)
    clipped, valid = _convex.clip_edge_to_planes(start, end, prev, np.cross(face - prev, normal[..., None, :]))
    surface = clipped - normal[..., None, :] * size[0]
    face_dist = _dot(surface - face[..., :1, :], normal[..., None, :])
    pos = surface - 0.5 * face_dist[..., None] * normal[..., None, :]

    edges = hull.vert[hull.edge]
    edge_pts, axis_pts = _math.closest_segment_to_segment_points(
        edges[:, 0], edges[:, 1], start[..., None, :], end[..., None, :])
    delta = edge_pts - axis_pts
    best = np.argmin(_dot(delta, delta), axis=-1)
    idx = best[..., None, None]
    direction, length = _math.normalize_with_norm(np.take_along_axis(delta, idx, axis=-2)[..., 0, :])
    edge_pt = np.take_along_axis(edge_pts, idx, axis=-2)[..., 0, :]
    edge_dist = length - size[0]
    front = (_dot(hull.edge_face_normal[best], direction[..., None, :]) < 0).all(axis=-1)
    far_face = face_dist.max(axis=-1)
    closer = edge_dist < face_dist.min(axis=-1)
    oblique = (length**2 >= 1e-6) & (abs(_dot(direction, normal)) <= .99)
    prefer_edge = closer | (oblique & ((far_face >= 0) | (edge_dist > far_face)))
    use_edge = (length > 0) & front & (~valid | prefer_edge)

    empty = np.maximum(1, np.asarray(includemargin, dtype=face_dist.dtype))
    along = _dot(half_axis, normal)
    parallel = along * along < EDGE_TOL * EDGE_TOL * _dot(half_axis, half_axis)
    second = ~parallel & (face_dist[..., 1] < face_dist[..., 0])
    unused = np.broadcast_to(empty, face_dist.shape)[..., 1]
    face_dist = np.stack((np.where(second, face_dist[..., 1], face_dist[..., 0]),
                          np.where(parallel, face_dist[..., 1], unused)), axis=-1)
    pos[..., 0, :] = np.where(second[..., None], pos[..., 1, :], pos[..., 0, :])
    dist = np.where(valid[..., None], face_dist, empty)
    dist[..., 0] = np.where(use_edge, edge_dist, dist[..., 0])
    dist[..., 1] = np.where(use_edge, np.broadcast_to(empty, dist.shape)[..., 1], dist[..., 1])
    pos[..., 0, :] = np.where(use_edge[..., None], edge_pt - 0.5 * edge_dist[..., None] * direction, pos[..., 0, :])
    normals = np.stack((np.where(use_edge[..., None], direction, -normal), -normal), axis=-2)
    return dist, convex_pos[..., None, :] + pos @ convex_mat.swapaxes(-1, -2), normals @ convex_mat.swapaxes(-1, -2)


def candidates(m: Model, d: Data) -> Data:
    rows = tables(m.cast(d.dtype))
    if not rows:
        return d
    dist, pos, frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    for slots, cap, convex, size, box, shape, margin in rows:
        collide = _capsule_box if box else _capsule_convex
        dist[:, slots], pos[:, slots], normals = collide(
            d.geom_xpos[:, cap], d.geom_xmat[:, cap], size,
            d.geom_xpos[:, convex], d.geom_xmat[:, convex], shape, margin)
        frame[:, slots] = _math.make_frame(normals)
    return d.replace(cand_dist=dist, cand_pos=pos, cand_frame=frame)


def run(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    result = candidates(model, d)
    return d if result is d else _contact_compact.compact(model, result)
