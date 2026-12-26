# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: batched addition of a pre-scaled increment.
"""Final velocity update of mj_RungeKutta."""

import numpy as np


def rk4_final_velocity(qvel: np.ndarray, delta_qvel: np.ndarray) -> np.ndarray:
    """Add the timestep-weighted increment to the step-start qvel, both (nenv, nv)."""
    return qvel + delta_qvel
