# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: normal projection only.
"""Zero-margin normal gap for the interior of a cylinder end cap."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_cap_gap",
    summary="Signed normal gap between an ellipsoid and the interior of a cylinder end cap.",
    reference=("ellipsoid_cap_gap",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def ellipsoid_cap_gap(ellipsoid_pos, ellipsoid_mat, ellipsoid_size,
                      cylinder_pos, cylinder_mat, cylinder_size, cap_sign):
    """Return (valid, gap) per environment, including signed distances for separated rows.

    Rotations map local to world; cap_sign (+1 or -1) selects the unique facing
    cap along cylinder local z. The nearest ellipsoid support point must project
    strictly inside that disk; this is not a rim or side-wall collision test.
    """
    normal = cylinder_mat[..., :, 2] * np.asarray(cap_sign, dtype=cylinder_mat.dtype)[..., None]
    local_normal = np.einsum('...ij,...i->...j', ellipsoid_mat, normal)
    support_radius = np.linalg.norm(ellipsoid_size * local_normal, axis=-1)
    center_height = np.sum((ellipsoid_pos - cylinder_pos) * normal, axis=-1)
    gap = center_height - cylinder_size[..., 1] - support_radius
    return gap < 0, gap
