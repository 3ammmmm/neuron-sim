# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched clamped line projection.
"""Closest witnesses from the two support pairs of a difference-space segment."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_segment_witness",
    summary="Closest witnesses from the two support pairs of a difference-space segment.",
    reference=("segment_witness",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def segment_witness(support1, support2):
    """Return a point on each body; inputs end in (two matching endpoints, xyz)."""
    diff = support1 - support2
    direction = diff[..., 1, :] - diff[..., 0, :]
    norm2 = np.sum(direction * direction, axis=-1, keepdims=True)
    numerator = np.sum(diff[..., 1, :] * direction, axis=-1, keepdims=True)
    first = np.zeros_like(norm2)
    np.divide(numerator, norm2, out=first, where=norm2 >= 1e-30)
    first = np.clip(first, 0, 1)
    second = 1 - first
    return (first * support1[..., 0, :] + second * support1[..., 1, :],
            first * support2[..., 0, :] + second * support2[..., 1, :])
