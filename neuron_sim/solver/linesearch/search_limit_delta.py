# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis.
"""Relative PrimalSearch cost of one assembled unilateral limit row."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_limit_delta",
    summary="Relative line-search cost of one assembled unilateral limit row.",
    reference=("limit_delta",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def limit_delta(Jaref, Jv, efc_D, alpha):
    """Return candidate minus starting cost, with one scalar per environment."""
    step = alpha * Jv
    end = Jaref + step
    start_neg = np.minimum(Jaref, 0)
    end_neg = np.minimum(end, 0)
    difference = np.where((Jaref < 0) & (end < 0), step, end_neg - start_neg)
    return 0.5 * efc_D * difference * (end_neg + start_neg)
