# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched, masked PrimalSearch rows.
"""Evaluate a line-search candidate in constraint row space."""

import numpy as np


def trial_row_residual(Jaref, Jv, alpha, efc_active):
    """Apply one alpha per environment to its row residuals; return zero in unused slots."""
    return np.where(efc_active, Jaref + alpha[:, None] * Jv, 0)
