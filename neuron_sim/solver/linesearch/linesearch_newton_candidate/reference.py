# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate the batched Newton candidate.
"""Newton trial alpha, before endpoint evaluation or acceptance."""


def newton_candidate(alpha, deriv_0, deriv_1):
    """Use the current point's evaluated derivatives (deriv_1 already includes the zero guard)."""
    return alpha - deriv_0 / deriv_1
