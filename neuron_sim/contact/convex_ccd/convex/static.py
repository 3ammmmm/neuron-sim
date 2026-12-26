# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0).
# Changes: static slot table.
"""Shared fixed-size manifold slot table."""

import numpy as np

PREVIOUS_OR_SELF = np.tril(np.ones((4, 4), dtype=bool))
PREVIOUS_OR_SELF.flags.writeable = False
