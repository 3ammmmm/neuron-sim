# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Shared primitive ray constants and six-face coordinate indices."""

import numpy as np

MINVAL = 1e-15
BOX_AXIS = np.array((0, 1, 2, 0, 1, 2), dtype=np.int32)
BOX_IFACE = np.array(((1, 2), (0, 2), (0, 1), (1, 2), (0, 2), (0, 1)), dtype=np.int32)
BOX_SIDE = np.array((1, 1, 1, -1, -1, -1), dtype=np.int32)
BOX_AXIS.flags.writeable = False
BOX_IFACE.flags.writeable = False
BOX_SIDE.flags.writeable = False
