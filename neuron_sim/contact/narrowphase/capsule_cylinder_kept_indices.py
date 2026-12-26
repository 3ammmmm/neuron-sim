# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: batched ordered queries.
"""Distinct-contact selection for ordered legacy CCD queries."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_cylinder_kept_indices",
    summary="Compact source indices of distinct legacy capsule-cylinder contacts.",
    reference=("kept_indices",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def kept_indices(main_pos, valid, pos, tolerance):
    """Return compact source indices (N, 5), padded with -1 after the last contact.

    Source 0 is the existing main contact (N, 3); sources 1..4 are the ordered
    perturbations with validity (N, 4) and positions (N, 4, 3). The distance
    tolerance is already scaled by the smaller bounding radius (scalar or (N,)).
    """
    points = np.concatenate((main_pos[:, None], pos), axis=1)
    tolerance = np.asarray(tolerance, dtype=points.dtype)
    history = [np.ones(main_pos.shape[0], dtype=bool)]
    indices = np.full(points.shape[:2], -1, dtype=np.intp)
    indices[:, 0] = 0
    count = np.ones(main_pos.shape[0], dtype=np.intp)
    for source in range(1, points.shape[1]):
        keep = valid[:, source - 1].copy()
        for previous, accepted in enumerate(history):
            distance = np.linalg.norm(points[:, previous] - points[:, source], axis=1)
            keep &= ~(accepted & (distance <= tolerance))
        indices[keep, count[keep]] = source
        count += keep
        history.append(keep)
    return indices
