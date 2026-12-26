# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched REDUCE_NONE slot mapping.
"""Map ordered, matching contact records to one contact sensor's slots."""

import numpy as np


def record_slots(record_id, matched, capacity):
    """Pack integer IDs from [env, record] into [env, capacity]; empty slots are (-1, False)."""
    if record_id.ndim != 2 or record_id.dtype.kind != 'i':
        raise ValueError('expected signed integer record_id[env, record]')
    if matched.shape != record_id.shape or matched.dtype != np.bool_:
        raise ValueError('expected boolean matched[env, record]')
    source = np.full((record_id.shape[0], capacity), -1, dtype=record_id.dtype)
    rank = np.cumsum(matched, axis=1) - 1
    env, record = np.nonzero(matched & (rank < capacity))
    source[env, rank[env, record]] = record_id[env, record]
    valid = np.arange(capacity) < matched.sum(axis=1, keepdims=True)
    return source, valid
