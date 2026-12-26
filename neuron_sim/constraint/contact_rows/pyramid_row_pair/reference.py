# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Opposing efc_J rows for one selected pyramidal friction direction."""

import numpy as np


def pyramid_row_pair(normal, tangent, friction):
    """Map (..., nv) Jacobians and (...) coefficients to (..., 2, nv), positive edge first."""
    edge = tangent * np.asarray(friction)[..., None]
    return np.stack((normal + edge, normal - edge), axis=-2)
