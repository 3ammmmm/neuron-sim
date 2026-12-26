# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched witness fields.
"""Zero-margin contact fields for an already selected ellipsoid witness pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_pair_witness_fields",
    summary="Zero-margin signed distance and position for a selected ellipsoid witness pair.",
    reference=("ellipsoid_pair_witness_fields",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def ellipsoid_pair_witness_fields(x1, x2, normal):
    """Return signed dist (...) and world pos (..., 3) for (..., 3) witnesses.

    The supplied world unit normal points from geom 1 toward geom 2.
    """
    return ((x2 - x1) * normal).sum(axis=-1), (x1 + x2) * 0.5
