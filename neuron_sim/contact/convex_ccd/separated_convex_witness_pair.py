# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py, src/engine/engine_collision_gjk.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched hull pairs; batched GJK and clipping; batched support.
"""Closest world-space witnesses on two strictly separated convex hulls."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math import reference as _math

OPERATOR = Operator(
    name="separated_convex_witness_pair",
    summary="Closest world-space witnesses on two strictly separated convex hulls.",
    reference=("separated_convex_witness_pair",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def _pick(points, idx):
    return np.take_along_axis(points, idx[..., None, None], axis=-2)[..., 0, :]


def _dot(left, right):
    return (left * right).sum(axis=-1)


def _points(verts, indices):
    return np.take_along_axis(verts, indices[..., None], axis=-2)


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


def _support(vertices, basis, direction, previous, box):
    local = _dot(basis.swapaxes(-1, -2), direction[..., None, :])
    if box:
        return ((vertices > 0) == (local >= 0)[..., None, :]).all(-1).argmax(-1)
    scores = _dot(vertices, local[..., None, :])
    best = scores.argmax(-1)
    if previous is not None:
        cached = np.take_along_axis(scores, previous[..., None], -1)[..., 0]
        best = np.where(cached == scores.max(-1), previous, best)
    return best


def separated_convex_witness_pair(vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, *, box_a=False, box_b=False,
                                  iterations=35):
    """Return (witness_a, witness_b) on the uninflated hulls, in input precision.

    Each local (..., V, 3) vertex set is nonempty. Positions and local-to-world
    matrices end in (3,) and (3, 3); all leading axes broadcast. Vertex order
    breaks support ties (prefer the cached maximizer, then the first maximum).
    For a MuJoCo box, pass its eight signed half-extent corners and set its
    box flag: zero direction components select positive local coordinates.
    The iteration budget defaults to MuJoCo's ccd_iterations. Touching and
    penetrating hulls are outside this query's contract.
    """
    batch = np.broadcast_shapes(vert_a.shape[:-2], pos_a.shape[:-1], mat_a.shape[:-2],
                                vert_b.shape[:-2], pos_b.shape[:-1], mat_b.shape[:-2])
    offset = np.broadcast_to(pos_b - pos_a, batch + (3,))
    verts_a = vert_a @ mat_a.swapaxes(-1, -2) - offset[..., None, :]
    verts_b = np.broadcast_to(vert_b @ mat_b.swapaxes(-1, -2), batch + vert_b.shape[-2:])
    direction = _math.normalize(offset)
    last_a = _support(vert_a, mat_a, direction, None, box_a)
    last_b = _support(vert_b, mat_b, -direction, None, box_b)
    ids_a, ids_b = (np.repeat(idx[..., None], 3, -1) for idx in (last_a, last_b))
    weights = np.zeros(ids_a.shape, verts_a.dtype)
    weights[..., 0] = 1
    delta = _pick(verts_b, last_b) - _pick(verts_a, last_a)
    active = np.ones(last_a.shape, bool)
    for _ in range(iterations - 1):
        direction = _math.normalize(delta)
        last_a = _support(vert_a, mat_a, direction, last_a, box_a)
        last_b = _support(vert_b, mat_b, -direction, last_b, box_b)
        active &= ~((ids_a == last_a[..., None]) & (ids_b == last_b[..., None])).any(-1)
        if not active.any():
            break
        trial_a = np.concatenate((ids_a, last_a[..., None]), -1)
        trial_b = np.concatenate((ids_b, last_b[..., None]), -1)
        trial, index, bary = _simplex(_points(verts_b, trial_b) - _points(verts_a, trial_a))
        previous_dist = _dot(delta, delta)
        trial_dist = _dot(trial, trial)
        active &= trial_dist <= previous_dist
        delta = np.where(active[..., None], trial, delta)
        ids_a = np.where(active[..., None], np.take_along_axis(trial_a, index, -1), ids_a)
        ids_b = np.where(active[..., None], np.take_along_axis(trial_b, index, -1), ids_b)
        weights = np.where(active[..., None], bary, weights)
        active &= trial_dist < previous_dist
    witness_a = (_points(verts_a, ids_a) * weights[..., None]).sum(-2)
    witness_b = (_points(verts_b, ids_b) * weights[..., None]).sum(-2)
    return pos_b + witness_a, pos_b + witness_b
