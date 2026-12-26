# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: batched Cholesky solve.
"""Newton search direction from MJX's _update_gradient and solve."""

from neuron_sim.primitives.chol import reference as _chol


def newton_direction(h, grad):
    """Return p satisfying H p = -grad for a batch of symmetric positive definite H."""
    lower, _ = _chol.factor(h)
    return -_chol.solve(lower, grad)
