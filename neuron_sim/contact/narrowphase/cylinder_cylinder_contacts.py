# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched cylinder pairs.
"""Pair-local contacts for the libccd (non-native CCD) cylinder perturbation path."""

# Matrix-vector products follow mji_mulMatVec3 in mujoco/src/engine/engine_inline.h (MuJoCo 4.1.0).

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="cylinder_cylinder_contacts",
    summary="Up to five contacts of a cylinder pair from portal refinement with small trial rotations.",
    reference=("cylinder_cylinder_contacts",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _select(mask, new, old):
    return np.where(mask[..., None], new, old)


def _mv(matrix, vector):
    return (matrix[..., 0] * vector[..., 0, None] + matrix[..., 1] * vector[..., 1, None]
            + matrix[..., 2] * vector[..., 2, None])


def _support(pos, mat, size, direction, margin):
    local = _mv(mat.swapaxes(-1, -2), direction)
    radius = np.linalg.norm(local[..., :2], axis=-1, keepdims=True)
    radial = local[..., :2] / np.where(radius > 1e-15, radius, 1) * size[..., :1]
    point = np.concatenate((np.where(radius > 1e-15, radial, 0),
                            np.sign(local[..., 2:]) * size[..., 1:2]), axis=-1)
    return pos + _mv(mat, point + local * margin[..., None] * 0.5)


def _witness(center, first, second, third, face):
    """Interpolate the portal midpoint and find its closest point to the origin."""
    origin, left, middle, right = (vertex[..., :3] for vertex in (center, first, second, third))
    weights = np.stack((_dot(np.cross(left, middle), right), _dot(np.cross(right, middle), origin),
                        _dot(np.cross(origin, left), right), _dot(np.cross(middle, left), origin)), axis=-1)
    flat = np.stack((np.zeros_like(weights[..., 0]), _dot(np.cross(middle, right), face),
                     _dot(np.cross(right, left), face), _dot(np.cross(left, middle), face)), axis=-1)
    weights = _select(np.sum(weights, axis=-1) <= np.finfo(np.float64).eps, flat, weights)
    total = np.sum(weights, axis=-1, keepdims=True)
    mids = np.stack([vertex[..., 3:] for vertex in (center, first, second, third)], axis=-2)
    pos = np.sum(mids * (weights / np.where(total != 0, total, 1))[..., None], axis=-2)
    projected = face * _dot(left, face)[..., None]
    inside = np.ones(left.shape[:-1], dtype=bool)
    closest = left
    for start, end in ((left, middle), (middle, right), (right, left)):
        edge = end - start
        inside &= _dot(np.cross(edge, projected - start), face) >= 0
        length = _dot(edge, edge)
        fraction = np.clip(-_dot(start, edge) / np.where(length > 0, length, 1), 0, 1)
        candidate = start + fraction[..., None] * edge
        closest = _select(_dot(candidate, candidate) < _dot(closest, closest), candidate, closest)
    return _select(inside, projected, closest), pos


def _penetration(pos1, mat1, size1, pos2, mat2, size2, margin, tolerance, iterations):
    """Minkowski portal refinement with packed (difference, midpoint) support vertices."""
    def support(direction):
        direction = _math.normalize(direction)
        left = _support(pos1, mat1, size1, direction, margin)
        right = _support(pos2, mat2, size2, -direction, margin)
        return np.concatenate((left - right, (left + right) * 0.5), axis=-1)

    eps = np.finfo(np.float64).eps
    origin = pos1 - pos2
    offset = np.zeros_like(origin)
    offset[..., 0] = 10 * eps
    origin = _select(np.all(np.abs(origin) < eps, axis=-1), offset, origin)
    center = np.concatenate((origin, (pos1 + pos2) * 0.5), axis=-1)
    first = support(-origin)
    left = first[..., :3]
    direction = np.cross(origin, left)
    possible = _dot(left, -_math.normalize(origin)) > eps
    segment = possible & (_dot(direction, direction) < eps)
    depth = np.linalg.norm(left, axis=-1)
    normal, pos = _math.normalize(left), first[..., 3:]
    valid = segment & (depth > eps)
    active = possible & ~segment
    if np.any(active):
        second = support(direction)
        active &= _dot(second[..., :3], _math.normalize(direction)) > eps
        direction = np.cross(left - origin, second[..., :3] - origin)
        swap = _dot(direction, origin) > 0
        first, second = _select(swap, second, first), _select(swap, first, second)
        direction = _select(swap, -direction, direction)
        ready = np.zeros_like(active)
        third = first.copy()
        while np.any(active):
            new = support(direction)
            vertex = new[..., :3]
            active &= _dot(vertex, _math.normalize(direction)) > eps
            replace_second = active & (_dot(np.cross(first[..., :3], vertex), origin) < -eps)
            replace_first = active & ~replace_second & (_dot(np.cross(vertex, second[..., :3]), origin) < -eps)
            found = active & ~(replace_first | replace_second)
            third = _select(found, new, third)
            ready |= found
            active &= ~found
            first, second = _select(replace_first, new, first), _select(replace_second, new, second)
            direction = np.cross(first[..., :3] - origin, second[..., :3] - origin)

        active = ready
        enclosed = np.zeros_like(active)
        steps = np.zeros_like(active, dtype=int)
        while np.any(active):
            left, middle, right = first[..., :3], second[..., :3], third[..., :3]
            face = _math.normalize(np.cross(middle - left, right - left))
            enclosed |= _dot(face, left) >= -eps
            new = support(face)
            height = _dot(new[..., :3], face)
            advance = height - np.maximum.reduce((_dot(left, face), _dot(middle, face), _dot(right, face)))
            stop = (advance <= tolerance) | (steps > iterations)
            found = active & enclosed & stop
            if np.any(found):
                witness, midpoint = _witness(center, first, second, third, face)
                length = np.linalg.norm(witness, axis=-1)
                valid |= found & (length > eps)
                depth = np.where(found, length, depth)
                normal, pos = _select(found, _math.normalize(witness), normal), _select(found, midpoint, pos)
            active &= ~stop & (enclosed | (height >= -eps))
            steps += enclosed
            divider = np.cross(new[..., :3], origin)
            side = _dot(left, divider) > 0
            change_first = active & ((side & (_dot(middle, divider) > 0)) | (~side & (_dot(right, divider) <= 0)))
            change_second = active & ~side & ~change_first
            third = _select(active & ~(change_first | change_second), new, third)
            first, second = _select(change_first, new, first), _select(change_second, new, second)
    return valid, margin - depth, pos, normal


def _round_normal(pos, center, mat, size):
    local = _mv(mat.swapaxes(-1, -2), pos - center)
    axial = np.abs(local[..., 2])
    radial = np.linalg.norm(local[..., :2], axis=-1)
    processed = ((axial <= 0.95 * size[..., 1]) &
                 (np.abs(size[..., 1] - axial) >= 0.25 * np.abs(size[..., 0] - radial)))
    local[..., 2] = 0
    return processed, _mv(mat, _math.normalize(local))


def cylinder_cylinder_contacts(pos1, mat1, size1, pos2, mat2, size2, *, margin=0,
                               ccd_tolerance=1e-6, ccd_iterations=35, multiccd=True):
    """Return valid, dist, pos, frame with five trial slots per broadcast pair.

    Centers end in 3, local-to-world matrices in (3, 3), sizes start with
    radius and half-length. Leading axes broadcast, e.g. (environment, pair).
    Margin is the effective pair margin. Invalid slots are zero-filled.
    For parallel cylinders the larger signed gap identifies the limiting
    surface. In the side case, keep the pivot and all trial witnesses relative
    to the first center so a world translation cannot erase the rim motion.
    """
    margin = np.asarray(margin, dtype=pos1.dtype)
    shape = np.broadcast_shapes(pos1.shape[:-1], mat1.shape[:-2], size1.shape[:-1],
                                pos2.shape[:-1], mat2.shape[:-2], size2.shape[:-1], margin.shape)
    pos1, pos2 = (np.broadcast_to(pos, shape + (3,)) for pos in (pos1, pos2))

    origin = 0
    if multiccd:
        axis = mat1[..., :, 2]
        parallel = np.all(np.cross(axis, mat2[..., :, 2]) == 0, axis=-1)
        offset = pos2 - pos1
        axial_gap = np.abs(_dot(axis, offset)) - size1[..., 1] - size2[..., 1]
        radial_gap = np.linalg.norm(np.cross(axis, offset), axis=-1) - size1[..., 0] - size2[..., 0]
        origin = _select(parallel & (radial_gap > axial_gap), pos1, 0)
        pos1, pos2 = pos1 - origin, pos2 - origin

    def query(center1, rot1, center2, rot2):
        hit, dist, pos, normal = _penetration(center1, rot1, size1, center2, rot2, size2,
                                              margin, ccd_tolerance, ccd_iterations)
        fix1, norm1 = _round_normal(pos, pos1, mat1, size1)
        fix2, norm2 = _round_normal(pos, pos2, mat2, size2)
        fixed = _select(fix1 & fix2, _math.normalize(norm1 - norm2), _select(fix1, norm1, -norm2))
        return hit, dist, pos, _math.make_frame(_select(fix1 | fix2, fixed, normal))

    base, distance, pivot, frame = query(pos1, mat1, pos2, mat2)
    valid = np.zeros(base.shape + (5,), dtype=bool)
    positions = np.zeros(valid.shape + (3,), dtype=pivot.dtype)
    frames = np.zeros(valid.shape + (3, 3), dtype=pivot.dtype)
    valid[..., 0] = base
    positions[..., 0, :] = _select(base, pivot + origin, 0)
    frames[..., 0, :, :] = np.where(base[..., None, None], frame, 0)
    if multiccd and np.any(base):
        threshold = 1e-3 * np.minimum(np.linalg.norm(size1[..., :2], axis=-1),
                                      np.linalg.norm(size2[..., :2], axis=-1))
        rel1, rel2 = pivot - pos1, pivot - pos2
        for index, (axis, angle) in enumerate(((1, -0.001), (1, 0.001), (2, -0.001), (2, 0.001)), 1):
            rot = _math.quat_to_mat(_math.axis_angle_to_quat(frame[..., axis, :], angle))
            inv = rot.swapaxes(-1, -2)
            hit, _, pos, trial_frame = query(pos1 - (_mv(rot, rel1) - rel1), rot @ mat1,
                                             pos2 - (_mv(inv, rel2) - rel2), inv @ mat2)
            pos = pos + origin
            delta = np.linalg.norm(positions[..., :index, :] - pos[..., None, :], axis=-1)
            keep = base & hit & ~np.any(valid[..., :index] & (delta <= threshold[..., None]), axis=-1)
            valid[..., index] = keep
            positions[..., index, :] = _select(keep, pos, 0)
            frames[..., index, :, :] = np.where(keep[..., None, None], trial_frame, 0)
    return valid, np.where(valid, distance[..., None], 0), positions, frames
