# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched pair query.
"""Single sphere–ellipsoid contact with native CCD disabled."""

import numpy as np

from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import _dot, _mv, _select
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="sphere_ellipsoid_libccd",
    summary="One contact of a sphere against an ellipsoid from portal refinement, with a corrected ellipsoid normal.",
    reference=("sphere_ellipsoid_libccd",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_CCD_EPS = float(np.finfo(float).eps)


def _unit(vector):
    length = np.sqrt(_dot(vector, vector))
    tiny = length < 1e-15
    return _select(tiny, np.eye(3, dtype=vector.dtype)[0], vector * (1 / np.where(tiny, 1, length))[..., None])


def _midpoint(center, first, second, third, edge12, edge13, face):
    """Use libccd findPos order for doubles and chord coordinates for singles."""
    origin, left = center[..., :3], first[..., :3]
    if origin.dtype == np.float64:
        middle, right = second[..., :3], third[..., :3]
        weights = np.stack((_dot(np.cross(left, middle), right), _dot(np.cross(right, middle), origin),
                            _dot(np.cross(origin, left), right), _dot(np.cross(middle, left), origin)))
        flat = sum(weights) < _CCD_EPS
        planar = np.stack((np.zeros_like(weights[0]), _dot(np.cross(middle, right), face),
                           _dot(np.cross(right, left), face), _dot(np.cross(left, middle), face)))
        weights = np.where(flat, planar, weights)
        total = sum(weights)
        inverse = 1 / np.where(total == 0, 1, total)
        points = sum(vertex[..., 3:] * weight[..., None] for vertex, weight in
                     zip((center, first, second, third), weights, strict=True)) * inverse[..., None]
        return (points[..., :3] + points[..., 3:]) * 0.5
    area = np.cross(edge12, edge13)
    volume = _dot(area, left - origin)
    flat = volume <= _CCD_EPS
    denominator = np.where(flat, _dot(area, face), volume)
    denominator = np.where(denominator != 0, denominator, 1)
    center_weight = np.where(flat, 0, _dot(area, left)) / denominator
    radial = np.cross(origin, left)
    second_weight = np.where(flat, _dot(np.cross(edge13, left), face), _dot(radial, edge13)) / denominator
    third_weight = np.where(flat, _dot(np.cross(left, edge12), face), -_dot(radial, edge12)) / denominator
    mid = first[..., 3:6]
    return (mid + center_weight[..., None] * (center[..., 3:] - mid)
            + second_weight[..., None] * (second[..., 3:6] - mid) + third_weight[..., None] * (third[..., 3:6] - mid))


def _witness(center, first, second, third, chord12, chord13, face):
    """Return the closest portal point and the corresponding world midpoint."""
    midpoint = _midpoint(center, first, second, third, chord12, chord13, face)
    left = first[..., :3]

    edge12 = second[..., :3] - left
    edge13 = third[..., :3] - left
    square12, square13 = _dot(edge12, edge12), _dot(edge13, edge13)
    mixed = _dot(edge12, edge13)
    along12, along13 = _dot(left, edge12), _dot(left, edge13)
    determinant = square13 * square12 - mixed * mixed
    usable = np.abs(determinant) >= _CCD_EPS
    weight12 = (along13 * mixed - square13 * along12) / np.where(usable, determinant, 1)
    weight13 = (-weight12 * mixed - along13) / np.where(usable, square13, 1)

    def equal_one(value):
        return np.abs(value - 1) < _CCD_EPS * np.maximum(1, np.abs(value))

    inside = (usable & (weight12 > -_CCD_EPS) & (weight13 > -_CCD_EPS)
              & ((weight12 < 1) | equal_one(weight12)) & ((weight13 < 1) | equal_one(weight13))
              & ((weight12 + weight13 < 1) | equal_one(weight12 + weight13)))
    projected = left + weight12[..., None] * edge12 + weight13[..., None] * edge13
    closest = None
    for vertex, end in ((left, second[..., :3]), (left, third[..., :3]), (second[..., :3], third[..., :3])):
        edge = end - vertex
        square = _dot(edge, edge)
        fraction = -_dot(vertex, edge) / np.where(square > 0, square, 1)
        point = _select(fraction < _CCD_EPS, vertex,
                        _select((fraction > 1) | equal_one(fraction), end, vertex + fraction[..., None] * edge))
        closest = point if closest is None else _select(_dot(point, point) < _dot(closest, closest), point, closest)
    return _select(inside, projected, closest), midpoint


def _penetration(pos1, mat1, size1, pos2, mat2, size2, margin, tolerance, iterations):
    """Run the MPR portal traversal with this pair's support maps."""
    sphere_radius = size1[..., 0] + margin * 0.5
    double = pos1.dtype == np.float64

    def direction_unit(vector):
        if not double:
            return _math.normalize(vector)
        length = np.sqrt(_dot(vector, vector))
        return vector * (1 / np.where(length == 0, 1, length))[..., None]

    def support(direction, *, initial=False):
        local1 = _mv(mat1.swapaxes(-1, -2), direction)
        local2 = _mv(mat2.swapaxes(-1, -2), -direction)
        point2 = size2 * _unit(local2 * size2)
        left = _mv(mat1, size1[..., :1] * local1 + margin[..., None] * 0.5 * local1)
        right = _mv(mat2, point2 + margin[..., None] * 0.5 * local2)
        if double:
            return np.concatenate(((pos1 + left) - (pos2 + right), pos1 + left, pos2 + right), axis=-1)
        vertex = (pos1 + left) - (pos2 + right) if initial else (pos1 - pos2) + (left - right)
        return np.concatenate((vertex,
                               ((pos1 + left) + (pos2 + right)) * 0.5, direction), axis=-1)

    def edge(start, end):
        """Return a support chord and its height along the starting direction.

        For unit vectors u and v, u·(v-u) = -|v-u|²/2.
        Using that identity avoids subtracting
        nearly equal support heights on the last float32 portal faces.
        """
        delta = end[..., 6:] - start[..., 6:]
        local = _mv(mat2.swapaxes(-1, -2), delta)
        base = size2 * _mv(mat2.swapaxes(-1, -2), start[..., 6:])
        change = size2 * local
        length = np.linalg.norm(base, axis=-1, keepdims=True)
        new_length = np.linalg.norm(base + change, axis=-1, keepdims=True)
        diff = np.sum(change * (2 * base + change), axis=-1, keepdims=True) / (length + new_length)
        unit_delta = (change - base * (diff / length)) / new_length
        sphere = _mv(mat1, (size1[..., :1] + margin[..., None] * 0.5) * _mv(mat1.swapaxes(-1, -2), delta))
        chord = sphere + _mv(mat2, size2 * unit_delta + margin[..., None] * 0.5 * local)
        height = -0.5 * ((sphere_radius + margin * 0.5) * _dot(delta, delta)
                         + length[..., 0] * _dot(unit_delta, unit_delta))
        return chord, height

    eps = _CCD_EPS
    origin = pos1 - pos2
    offset = np.zeros_like(origin)
    offset[..., 0] = 10 * eps
    origin = _select(np.all(np.abs(origin) < eps, axis=-1), origin + offset, origin)
    center = np.concatenate((origin, pos1, pos2) if double else (origin, (pos1 + pos2) * 0.5), axis=-1)
    initial = -origin * (1 / np.sqrt(_dot(origin, origin)))[..., None]
    first = support(initial, initial=True)
    left = first[..., :3]
    direction = np.cross(origin, left)
    possible = _dot(left, initial) >= eps
    segment = possible & (_dot(direction, direction) < eps)
    depth = np.linalg.norm(left, axis=-1)
    normal, pos = left * (1 / np.where(depth > 0, depth, 1))[..., None], first[..., 3:6]
    if double:
        pos = (pos + first[..., 6:]) * 0.5
    valid = segment
    active = possible & ~segment
    if np.any(active):
        direction = direction_unit(direction)
        second = support(direction)
        active &= _dot(second[..., :3], direction) > eps
        direction = np.cross(left - origin, second[..., :3] - origin)
        swap = _dot(direction, origin) > 0
        first, second = _select(swap, second, first), _select(swap, first, second)
        direction = _select(swap, -direction, direction)
        ready = np.zeros_like(active)
        third = first.copy()
        while np.any(active):
            direction = direction_unit(direction)
            new = support(direction)
            vertex = new[..., :3]
            active &= _dot(vertex, direction) > eps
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
            left, axis = first[..., :3], first[..., 6:]
            if double:
                edge12, edge13 = second[..., :3] - left, third[..., :3] - left
                face = direction_unit(np.cross(edge12, edge13))
            else:
                (edge12, height12), (edge13, height13) = edge(first, second), edge(first, third)
                axial = _dot(axis, np.cross(edge12, edge13))
                face = _math.normalize(axial[..., None] * axis + height12[..., None] * np.cross(axis, edge13)
                                       - height13[..., None] * np.cross(axis, edge12))
            enclosed |= _dot(face, left) >= -eps
            new = support(face)
            height = _dot(new[..., :3], face)
            if double:
                offsets = (left, second[..., :3], third[..., :3])
                advance = np.minimum.reduce([height - _dot(vertex, face) for vertex in offsets])
            else:
                offsets, heights = zip(*(edge(new, vertex) for vertex in (first, second, third)), strict=True)
                advance = -np.maximum.reduce(heights)
            stop = (advance <= tolerance) | (steps > iterations)
            if double:
                stop |= np.abs(advance - tolerance) < eps
            found = active & enclosed & stop
            if np.any(found):
                witness, midpoint = _witness(center, first, second, third, edge12, edge13, face)
                length = np.linalg.norm(witness, axis=-1)
                valid |= found & (length > eps)
                depth = np.where(found, length, depth)
                normal, pos = _select(found, direction_unit(witness), normal), _select(found, midpoint, pos)
            active &= ~stop & (enclosed | (height >= -eps))
            steps += enclosed
            divider = np.cross(new[..., :3], origin)
            side1, side2, side3 = (_dot(offset, divider) > 0 for offset in offsets)
            change_first = active & ((side1 & side2) | (~side1 & ~side3))
            change_second = active & ~side1 & ~change_first
            third = _select(active & ~(change_first | change_second), new, third)
            first, second = _select(change_first, new, first), _select(change_second, new, second)
    return valid, margin - depth, pos, normal


def _ellipsoid_normal(pos, size, initial, valid):
    """Correct the local outward normal at an interior or exterior midpoint."""
    square = size * size
    inverse = 1 / square
    scaled_dist = _dot(pos * pos, inverse) - 1
    inside = np.sum(pos * pos / square, axis=-1) <= 1
    active = valid & inside & (scaled_dist <= 0)
    normal = _unit(initial)
    processed = valid & ~inside
    for _ in range(30):
        if not np.any(active):
            break
        coeff = _dot(normal * normal, inverse)
        linear = _dot(pos * normal, inverse)
        det = linear * linear - coeff * scaled_dist
        step = (np.sqrt(np.maximum(det, 0)) - linear) / np.maximum(coeff, 1e-15)
        active &= (det >= 1e-15) & (coeff >= 1e-15) & (step >= 0)
        updated = _unit((pos + step[..., None] * normal) * inverse)
        change = np.linalg.norm(updated - normal, axis=-1)
        processed |= active
        normal = _select(active, updated, normal)
        active &= change >= 1e-6

    active = valid & ~inside
    lagrange = np.zeros_like(scaled_dist)
    weighted = pos * pos * square
    for _ in range(30):
        if not np.any(active):
            break
        reciprocal = 1 / (square + lagrange[..., None])
        term = weighted * reciprocal * reciprocal
        value = np.sum(term, axis=-1) - 1
        slope = 2 * _dot(term, reciprocal)
        delta = value / np.maximum(slope, 1e-15)
        active &= (value >= 1e-6) & (slope >= 1e-15) & (delta >= 1e-6)
        lagrange += np.where(active, delta, 0)
    outside_normal = _unit(pos / (square + lagrange[..., None]))
    return processed, _select(inside, normal, outside_normal)


def sphere_ellipsoid_libccd(pos1, mat1, size1, pos2, mat2, size2, *, margin=0,
                            ccd_tolerance=1e-6, ccd_iterations=35):
    """Return valid, dist, pos and row frame for each broadcast pair (sphere first).

    Centers and ellipsoid semiaxes end in 3, rotations in (3, 3); size1[..., 0]
    is the sphere radius. Invalid pairs have zero-filled floating fields.
    """
    margin = np.asarray(margin, dtype=pos1.dtype)
    shape = np.broadcast_shapes(pos1.shape[:-1], mat1.shape[:-2], size1.shape[:-1],
                                pos2.shape[:-1], mat2.shape[:-2], size2.shape[:-1], margin.shape)
    pos1, pos2 = (np.broadcast_to(pos, shape + (3,)) for pos in (pos1, pos2))
    valid, dist, pos, normal = _penetration(pos1, mat1, size1, pos2, mat2, size2, margin,
                                            ccd_tolerance, ccd_iterations)
    sphere = _mv(mat1, _unit(_mv(mat1.swapaxes(-1, -2), pos - pos1)))
    trans = mat2.swapaxes(-1, -2)
    processed, ellipsoid = _ellipsoid_normal(_mv(trans, pos - pos2), size2, _mv(trans, -normal), valid)
    direction = _unit(_select(processed, _unit(sphere - _mv(mat2, _unit(ellipsoid))), sphere))
    basis = np.eye(3, dtype=direction.dtype)[np.where(np.abs(direction[..., 1]) < 0.5, 1, 2)]
    tangent = _unit(np.cross(np.cross(direction, basis), direction))
    frame = np.stack((direction, tangent, np.cross(direction, tangent)), axis=-2)
    return valid, np.where(valid, dist, 0), _select(valid, pos, 0), np.where(valid[..., None, None], frame, 0)
