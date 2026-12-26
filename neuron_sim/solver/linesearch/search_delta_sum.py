# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalSearch/PrimalEval sum.
import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_delta_sum",
    summary="Sum of the mass cost change and the active row cost changes for one candidate step.",
    reference=("search_delta_sum",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def search_delta_sum(mass_delta, row_delta, efc_active):
    """Add (env,) mass changes to the active (env, row) changes for one candidate step."""
    return mass_delta + np.sum(row_delta, axis=1, where=efc_active)
