# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate PrimalEval derivative sums.

import numpy as np


def linesearch_derivative_sum(mass_slope, mass_curvature, row_slope, row_curvature, efc_active):
    """Sum derivatives at one candidate: mass (env,), rows and mask (env, row)."""
    slope = mass_slope + np.where(efc_active, row_slope, 0).sum(axis=1)
    curvature = mass_curvature + np.where(efc_active, row_curvature, 0).sum(axis=1)
    return slope, curvature
