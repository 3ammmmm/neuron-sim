# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched single-slot REDUCE_MINDIST.
"""Select a single contact record per environment and sensor."""

import numpy as np


def mindist(mask, contact_dist):
    """Reduce mask[env, sensor, slot] with contact_dist[env, slot] in C contact order.

    Return (valid, index), both shaped [env, sensor]. Ignore index (zero) when invalid.
    """
    if mask.ndim != 3 or mask.dtype != np.bool_ or contact_dist.shape != (mask.shape[0], mask.shape[2]):
        raise ValueError("expected boolean mask[env, sensor, slot] and contact_dist[env, slot]")
    valid = mask.any(axis=-1)
    if not mask.shape[-1]:
        return valid, np.zeros(valid.shape, dtype=np.intp)
    distance = np.where(mask, contact_dist[:, None, :], np.inf)
    return valid, distance.argmin(axis=-1)
