# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: batch axis and fixed masked iterations.
"""Bisection trial alpha from resident line-search endpoints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ls_bisect_candidate",
    summary="Midpoint of two resident line-search endpoints as the next trial step.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, lo, hi):
    """Borrow two per-environment scalars and return an owned midpoint tile."""
    if lo.shape != (1, 1) or hi.shape != (1, 1):
        raise ValueError('expected one left and one right endpoint per environment')
    mid = cx.binary('add', lo, hi)
    cx.issue('scale', mid, mid, 0.5)
    return mid
