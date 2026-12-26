# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: return batched primalSearchBracket indices.
import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_endpoint_choice",
    summary="Indices of the new left and right endpoints of an ordered line-search bracket.",
    reference=("search_endpoint_choice",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def search_endpoint_choice(pl, pr, pnew):
    """Return (left, right) indices into (pl, pr, pnew) for active, ordered brackets only."""
    replace_left = pnew.deriv_0 < 0
    return np.where(replace_left, 2, 0), np.where(replace_left, 1, 2)
