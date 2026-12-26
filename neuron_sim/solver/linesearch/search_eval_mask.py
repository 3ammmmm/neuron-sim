# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch PrimalSearch evaluation accounting.

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="search_eval_mask",
    summary="Which environments run one more line-search evaluation, and the budget left after it.",
    reference=("search_eval_mask",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def search_eval_mask(remaining, done_before):
    """Return (execute, remaining_after) for one evaluation opportunity per environment."""
    remaining = np.asarray(remaining)
    done_before = np.asarray(done_before)
    if remaining.ndim != 1 or remaining.shape != done_before.shape:
        raise ValueError('expected one remaining budget and done flag per environment')
    execute = (remaining > 0) & (done_before == 0)
    return execute, remaining - execute
