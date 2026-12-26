# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident endpoint selection only.
"""Commit precomputed line-search endpoints under the round-entry participation bit."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="linesearch_endpoint_commit",
    summary="Commit the next line-search endpoints where the environment takes part in the round.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, active, lo, hi, next_lo, next_hi):
    """Borrow a bit and four [128,G,1,4] LSPoints (alpha, cost, deriv_0, deriv_1); return two owned points."""
    if active.shape != (1, 1) or any(point.shape != (1, 4) for point in (lo, hi, next_lo, next_hi)):
        raise ValueError('expected one participation bit and four complete LSPoints per environment')

    def commit(old, candidate):
        result = cx.binary('copy', old)
        for field in range(4):
            cx.issue('copy_if', result.cols(field), candidate.cols(field), active)
        return result

    return commit(lo, next_lo), commit(hi, next_hi)
