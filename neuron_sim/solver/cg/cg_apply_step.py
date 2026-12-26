# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis.
"""Trial acceleration and row residual updates following PrimalSearch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_apply_step",
    summary="Advance trial acceleration and row residual by one selected step per environment.",
    reference=("apply_step",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def apply_step(qacc, Jaref, search, Jv, alpha):
    """Return updated (qacc, Jaref) using one selected alpha per environment."""
    step = alpha[:, None]
    return qacc + step * search, Jaref + step * Jv
