# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched position read.
"""Position read by mjc_isDistinctContact after a successful legacy CCD query."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="legacy_query_position",
    summary="World-space position of a successful legacy CCD query for deduplication.",
    reference=("legacy_query_position",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def legacy_query_position(query_pos):
    """Return the query's world-space position (..., 3), already in the deduplication frame."""
    return query_pos
