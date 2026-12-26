# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched local DoF sum.
"""Velocity product in the forward pass of mj_rnePostConstraint."""

import numpy as np

from neuron_sim.types import Model


def postconstraint_velocity_term(model: Model, cdof_dot: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    """Return each body's own six-vector, without parent acceleration or cdof * qacc."""
    local = np.zeros((qvel.shape[0], model.nbody, 6), dtype=cdof_dot.dtype)
    for dof, body in enumerate(model.dof_bodyid):
        local[:, body] += cdof_dot[:, dof] * qvel[:, dof, None]
    return local
