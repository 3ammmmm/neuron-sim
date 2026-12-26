# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate the PrimalSearch equality row.

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="equality_search_delta",
    summary="Cost change of one equality constraint row along a line-search step.",
    reference=("equality_search_delta",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def equality_search_delta(Jaref, Jv, efc_D, alpha):
    """Return cost(alpha) - cost(0) elementwise for broadcast-compatible row inputs."""
    linear = Jv * (efc_D * Jaref)
    quadratic = 0.5 * (Jv * efc_D * Jv)
    return alpha * alpha * quadratic + alpha * linear
