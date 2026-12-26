# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: batch axis and fixed masked iterations.
"""Bisection trial alpha from the current line-search endpoints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="linesearch_bisection_candidate",
    summary="Midpoint of the current line-search endpoints as the next trial step.",
    reference=("bisection_candidate",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def bisection_candidate(lo, hi):
    return 0.5 * (lo + hi)
