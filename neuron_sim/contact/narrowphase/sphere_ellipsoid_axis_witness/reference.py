# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: axis support points.
"""External shallow contact, in (sphere, ellipsoid) pair order."""

import numpy as np


def sphere_ellipsoid_axis_witness(radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat):
    """Return both world surface points (..., 3), sphere first.

    Requires an exterior sphere center on a principal axis, with overlapping
    surfaces. Columns of ellipsoid_mat are the principal axes in world space.
    """
    local = np.vecmat(sphere_pos - ellipsoid_pos, ellipsoid_mat)
    axis = np.argmax(np.abs(local), axis=-1, keepdims=True)
    sign = np.sign(np.take_along_axis(local, axis, axis=-1))
    outward = sign * np.take_along_axis(ellipsoid_mat, axis[..., None], axis=-1)[..., 0]
    semiaxis = np.asarray(size, dtype=local.dtype)[axis]
    return sphere_pos - np.asarray(radius, dtype=local.dtype) * outward, ellipsoid_pos + semiaxis * outward
