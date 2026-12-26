# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch one PrimalSearch limit row.
"""Directional derivatives of one assembled unilateral limit row."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_limit_derivatives",
    summary="Slope and curvature of one unilateral limit row's cost at each trial step.",
    reference=("limit_derivatives",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def limit_derivatives(Jaref, Jv, efc_D, alpha):
    """Return slope and curvature at each trial step; a zero residual is inactive."""
    residual = Jaref + alpha * Jv
    active = residual < 0
    weighted_direction = efc_D * Jv
    return np.where(active, residual * weighted_direction, 0), np.where(active, Jv * weighted_direction, 0)
