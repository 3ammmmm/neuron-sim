# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched Jv with padded rows.
"""Row-space search direction prepared by mj_solPrimal's PrimalSearch."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_row_slope",
    summary="Row-space slope of the constraint residual along a search direction.",
    reference=("search_row_slope",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def search_row_slope(efc_J, efc_active, search):
    """Return (nenv, nrow) residual slopes; unassembled row slots are zero."""
    slope = np.einsum('erv,ev->er', efc_J, search)
    return np.where(efc_active, slope, 0)
