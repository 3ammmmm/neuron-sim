# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py, src/engine/engine_util_misc.c (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops, C wrapping semantics. C -> NumPy, fixed-step masked angle-variable inside solver.
"""Sphere and cylinder wrapping, broadcasting over all leading axes."""

import numpy as np


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _norm(vector):
    return np.sqrt(_dot(vector, vector))


def _normalize(vector):
    length = _norm(vector)
    fallback = np.zeros_like(vector)
    fallback[..., 0] = 1
    divisor = np.where(length < 1e-15, 1, length)[..., None]
    normalized = vector * (1 / divisor) if vector.shape[-1] == 3 else vector / divisor
    return np.where((length < 1e-15)[..., None], fallback, normalized)


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _angle(first, second):
    return np.arctan2(_cross(first, second), _dot(first, second))


def _intersect(first, second, third, fourth):
    delta0, delta1 = second - first, fourth - third
    determinant = _cross(delta0, delta1)
    sign = np.where(determinant > 0, 1, -1).astype(first.dtype)
    offset, other = first - third, second - fourth
    return ((np.abs(determinant) >= 1e-15) & (_cross(delta1, offset) * sign >= 0)
            & (_cross(delta1, other) * sign < 0) & (_cross(delta0, offset) * sign >= 0)
            & (_cross(delta0, other) * sign < 0))


def wrap_circle(end, side, sidesite, radius):
    """Return arc length (-1 for no wrap) and concatenated 2D tangent points."""
    first, second = end[..., :2], end[..., 2:]
    sqlen0, sqlen1, sqrad = _dot(first, first), _dot(second, second), radius * radius
    delta = second - first
    squared = _dot(delta, delta)
    fraction = np.clip(-_dot(delta, first) / np.maximum(1e-15, squared), 0, 1)
    nearest = first + fraction[..., None] * delta
    clear = _dot(nearest, nearest) > sqrad
    winding = _angle(first, side) + _angle(side, second)
    straight = clear & (~sidesite | (np.abs(winding - _angle(first, second)) < np.pi))
    root0, root1 = np.sqrt(np.maximum(0, sqlen0 - sqrad)), np.sqrt(np.maximum(0, sqlen1 - sqrad))
    solutions, goodness = [], []
    for sign in (1, -1):
        tangent0 = np.stack((first[..., 1], -first[..., 0]), axis=-1)
        tangent1 = np.stack((-second[..., 1], second[..., 0]), axis=-1)
        point0 = (first * sqrad[..., None] + sign * (radius * root0)[..., None] * tangent0)
        point0 /= np.maximum(1e-15, sqlen0)[..., None]
        point1 = (second * sqrad[..., None] + sign * (radius * root1)[..., None] * tangent1)
        point1 /= np.maximum(1e-15, sqlen1)[..., None]
        goodness.append(np.where(_intersect(first, point0, second, point1), -10000,
                                 -_dot(point0 - point1, point0 - point1)))
        solutions.append((point0, point1))
    choice = np.where(sidesite, winding > 0, goodness[0] <= goodness[1])
    point0 = np.where(choice[..., None], solutions[1][0], solutions[0][0])
    point1 = np.where(choice[..., None], solutions[1][1], solutions[0][1])
    cross = -_cross(point0, point1)
    angle = np.arctan2(np.abs(cross), _dot(point0, point1))
    angle = np.where((angle > 1e-6) & (((cross > 0) & choice) | ((cross < 0) & ~choice)),
                     2 * np.pi - angle, angle)
    arc = winding - _angle(first, point0) - _angle(point1, second)
    length = radius * np.where(sidesite, np.abs(arc), angle)
    invalid = ((sqlen0 < sqrad) | (sqlen1 < sqrad) | (radius < 1e-15)
               | (squared < 1e-15) | straight | _intersect(first, point0, second, point1))
    points = np.concatenate((point0, point1), axis=-1)
    return np.where(invalid, -1, length), np.where(invalid[..., None], 0, points)


def wrap_inside(end, radius, maxiter=5, tolerance=1e-6):
    """Fixed-step Newton solve in C's angle variable, with masked convergence."""
    first, second = end[..., :2], end[..., 2:]
    len0, len1 = _norm(first), _norm(second)
    delta = second - first
    squared = _dot(delta, delta)
    fraction = -_dot(delta, first) / np.maximum(1e-15, squared)
    nearest = first + fraction[..., None] * delta
    invalid = ((len0 <= radius) | (len1 <= radius) | (radius < 1e-15)
               | (len0 < 1e-15) | (len1 < 1e-15)
               | ((squared > 1e-15) & (fraction > 0) & (fraction < 1) & (_norm(nearest) <= radius)))
    ratio0 = np.clip(radius / np.maximum(1e-15, len0), 0, 1)
    ratio1 = np.clip(radius / np.maximum(1e-15, len1), 0, 1)
    cosine = (len0 * len0 + len1 * len1 - squared) / np.maximum(1e-15, 2 * len0 * len1)
    invalid |= cosine < -1 + 1e-15
    angle = np.arccos(np.clip(cosine, -1, 1))
    phi = np.full_like(len0, np.pi / 2)
    value = np.arcsin(ratio0) + np.arcsin(ratio1) - 2 * phi + angle
    fallback = (cosine > 1 - 1e-15) | (value > 0)
    active = ~invalid & ~fallback & (np.abs(value) > tolerance)
    for _ in range(maxiter):
        sine = np.sin(phi)
        derivative = np.cos(phi) * (
            ratio0 / np.maximum(1e-15, np.sqrt(np.maximum(0, 1 - sine * sine * ratio0 * ratio0)))
            + ratio1 / np.maximum(1e-15, np.sqrt(np.maximum(0, 1 - sine * sine * ratio1 * ratio1)))) - 2
        next_phi = phi - value / np.where(derivative < -1e-15, derivative, -1)
        failed = (derivative > -1e-15) | (next_phi > phi)
        next_phi = np.where(active & ~failed, next_phi, phi)
        sine = np.sin(next_phi)
        next_value = (np.arcsin(np.clip(ratio0 * sine, -1, 1))
                      + np.arcsin(np.clip(ratio1 * sine, -1, 1)) - 2 * next_phi + angle)
        failed |= next_value > tolerance
        fallback |= active & failed
        phi = next_phi
        value = next_value
        active &= ~failed & (np.abs(value) > tolerance)
    fallback |= active
    positive = _cross(first, second) > 0
    vector = _normalize(np.where(positive[..., None], first, second))
    rotation = phi - np.arcsin(np.clip(np.where(positive, ratio0, ratio1) * np.sin(phi), -1, 1))
    point = radius[..., None] * np.stack((np.cos(rotation) * vector[..., 0] - np.sin(rotation) * vector[..., 1],
                                         np.sin(rotation) * vector[..., 0] + np.cos(rotation) * vector[..., 1]), axis=-1)
    average = radius[..., None] * _normalize((first + second) * 0.5)
    point = np.where(fallback[..., None], average, point)
    point = np.where(invalid[..., None], 0, point)
    return np.where(invalid, -1, np.zeros_like(len0)), np.concatenate((point, point), axis=-1)


def wrap(x0, x1, xpos, xmat, radius, side, sidesite, is_sphere):
    """Return 3D arc length and wrap endpoints for batched single geometries."""
    local0 = np.einsum('...ji,...j->...i', xmat, x0 - xpos)
    local1 = np.einsum('...ji,...j->...i', xmat, x1 - xpos)
    local_side = np.einsum('...ji,...j->...i', xmat, side - xpos)
    axis0 = _normalize(local0)
    normal = np.cross(local0, local1)
    absolute = np.abs(axis0)
    index = np.where((absolute[..., 1] > absolute[..., 0]) & (absolute[..., 1] > absolute[..., 2]), 1, 0)
    index = np.where((absolute[..., 2] > absolute[..., 0]) & (absolute[..., 2] > absolute[..., 1]), 2, index)
    alternate = (np.arange(3) != index[..., None]).astype(x0.dtype)
    normal = np.where((_norm(normal) < 1e-15)[..., None], np.cross(axis0, alternate), normal)
    axis1 = _normalize(np.cross(_normalize(normal), axis0))
    axis0 = np.where(is_sphere[..., None], axis0, np.array([1, 0, 0], dtype=x0.dtype))
    axis1 = np.where(is_sphere[..., None], axis1, np.array([0, 1, 0], dtype=x0.dtype))
    end = np.stack((_dot(local0, axis0), _dot(local0, axis1),
                    _dot(local1, axis0), _dot(local1, axis1)), axis=-1)
    projected = _normalize(np.stack((_dot(local_side, axis0), _dot(local_side, axis1)), axis=-1))
    length, points = wrap_circle(end, projected * radius[..., None], sidesite, radius)
    inner_length, inner_points = wrap_inside(end, radius)
    inside = sidesite & (_norm(local_side) < radius)
    length = np.where(inside, inner_length, length)
    points = np.where(inside[..., None], inner_points, points)
    invalid = (length < 0) | (_norm(local0) < 1e-15) | (_norm(local1) < 1e-15)
    result0 = axis0 * points[..., 0, None] + axis1 * points[..., 1, None]
    result1 = axis0 * points[..., 2, None] + axis1 * points[..., 3, None]
    distance0, distance1 = _norm((local0 - result0)[..., :2]), _norm((local1 - result1)[..., :2])
    planar = distance0 + length + distance1
    denominator = np.where((planar > 0) & ~invalid, planar, 1)
    height0 = local0[..., 2] + (local1[..., 2] - local0[..., 2]) * distance0 / denominator
    height1 = local0[..., 2] + (local1[..., 2] - local0[..., 2]) * (distance0 + length) / denominator
    result0[..., 2] = np.where(is_sphere, result0[..., 2], height0)
    result1[..., 2] = np.where(is_sphere, result1[..., 2], height1)
    length = np.where(is_sphere, length, np.hypot(length, height1 - height0))
    point0 = np.einsum('...ij,...j->...i', xmat, result0) + xpos
    point1 = np.einsum('...ij,...j->...i', xmat, result1) + xpos
    return (np.where(invalid, -1, length), np.where(invalid[..., None], 0, point0),
            np.where(invalid[..., None], 0, point1))
