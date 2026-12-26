# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: single-row cost Hessian.
import numpy as np


def friction_curvature(efc_J, efc_D, efc_frictionloss, residual):
    """Return the acceleration-space cost Hessian for one active row per environment.

    efc_J has shape (..., nv); the other inputs share its leading shape.
    """
    bound = efc_frictionloss / np.where(efc_D != 0, efc_D, 1)
    weight = np.where(np.abs(residual) < bound, efc_D, 0)
    return weight[..., None, None] * efc_J[..., :, None] * efc_J[..., None, :]
