# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: batched equality rows only.
"""Newton curvature contribution of equality constraints."""

import numpy as np


def equality_curvature(mass, efc_J, efc_D, efc_active):
    """Add active equality rows (env, row, dof) to dense mass (env, dof, dof)."""
    weights = np.where(efc_active, efc_D, 0)
    return mass + (efc_J.swapaxes(-1, -2) * weights[:, None, :]) @ efc_J
