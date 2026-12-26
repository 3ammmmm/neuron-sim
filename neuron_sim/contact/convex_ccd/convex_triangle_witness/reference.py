# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched S2D/S1D.
"""Nearest subface of three supplied Minkowski support pairs."""

import numpy as np


def _dot(left, right):
    return (left * right).sum(axis=-1, keepdims=True)


def _projection(vertices):
    first, second, third = np.moveaxis(vertices, -2, 0)
    side21, side31, side32 = second - first, third - first, third - second
    normal = np.cross(side21, side31)
    pending = np.ones(first.shape[:-1] + (1,), dtype=bool)
    valid = np.zeros_like(pending)
    point = np.zeros_like(first)
    for direction, anchor, last in ((np.cross(side32, side21), second, False), (normal, first, False),
                                    (np.cross(side31, side32), third, True)):
        height, square = _dot(direction, anchor), _dot(direction, direction)
        use = pending & (square != 0) & (last | ((height != 0) & (square > 1e-15)))
        valid |= use
        point = np.where(use, direction * (height / np.where(use, square, 1)), point)
        pending &= ~use & (square != 0)
    return point, np.where(valid, normal, 0)


def _edge_weights(start, end):
    delta = end - start
    square = _dot(delta, delta)
    valid = square >= 1e-30
    point = end - (_dot(end, delta) / np.where(valid, square, 1)) * delta
    axis = 2 - np.abs(delta[..., ::-1]).argmax(axis=-1, keepdims=True)
    span = np.take_along_axis(-delta, axis, -1)
    left = np.take_along_axis(point - end, axis, -1) / np.where(valid, span, 1)
    right = np.take_along_axis(start - point, axis, -1) / np.where(valid, span, 1)
    interior = valid & (left > 0) & (right > 0)
    endpoint = valid & (left > 0)
    return np.where(interior, left, endpoint), np.where(interior, right, ~endpoint)


def triangle_witness(support_a, support_b):
    """Return (weights, witness_a, witness_b) for (..., 3 pairs, 3 xyz).

    Positive weights identify the selected subface in the original pair order.
    Inputs are floating arrays of the same precision in a common frame.
    """
    vertices = support_a - support_b
    point, normal = _projection(vertices)
    axis = np.abs(normal).argmax(axis=-1, keepdims=True)
    relative = vertices - point[..., None, :]
    areas = np.cross(np.roll(relative, -1, axis=-2), np.roll(relative, -2, axis=-2))
    cofactors = np.take_along_axis(areas, axis[..., None], -1)[..., 0]
    minor = np.take_along_axis(normal, axis, -1)
    inside = (cofactors != 0) & (minor != 0) & (np.signbit(cofactors) == np.signbit(minor))
    face = inside.all(axis=-1, keepdims=True)
    weights = cofactors / np.where(face, cofactors.sum(axis=-1, keepdims=True), 1)
    best = np.full_like(minor, np.inf)
    for opposite, (start, end) in enumerate(((1, 2), (0, 2), (0, 1))):
        left, right = _edge_weights(vertices[..., start, :], vertices[..., end, :])
        closest = left * vertices[..., start, :] + right * vertices[..., end, :]
        square = _dot(closest, closest)
        take = ~inside[..., opposite, None] & (square < best)
        edge = np.zeros_like(weights)
        edge[..., start], edge[..., end] = left[..., 0], right[..., 0]
        weights = np.where(take, edge, weights)
        best = np.where(take, square, best)
    return weights, (weights[..., None] * support_a).sum(axis=-2), (weights[..., None] * support_b).sum(axis=-2)
