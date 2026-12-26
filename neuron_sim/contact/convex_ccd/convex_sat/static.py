# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0).
# Changes: shared scalar cutoffs.
"""Shared SAT cutoffs for unit edge directions and face preference."""

EDGE_NORM2_MIN = 1e-6
INVALID_OVERLAP = 1e6
FACE_COS_LIMIT = 0.99
