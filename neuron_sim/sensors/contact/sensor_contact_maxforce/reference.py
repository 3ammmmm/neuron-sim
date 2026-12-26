# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched single-winner reduction.
"""Select the source contact for a single maxforce output record."""

import numpy as np


def select(matched, forcetorque, contact_id=None):
    """Return (slot, valid) per environment and sensor; a missing slot is -1.

    matched is the contact match's (env, sensor, slot) mask; forcetorque is the
    contact force's (env, slot, 6) result. Supply original (env, slot) contact ids when
    slots are not in C contact order, to break exact ties as C does.
    """
    nenv, _, nslot = matched.shape
    if matched.dtype != np.bool_ or forcetorque.shape != (nenv, nslot, 6):
        raise ValueError('expected a boolean match mask and a six-component wrench per slot')
    if contact_id is not None and (contact_id.shape != (nenv, nslot) or contact_id.dtype.kind not in 'iu'):
        raise ValueError('expected an integer contact id per environment and slot')
    valid = matched.any(axis=-1)
    if not nslot:
        return np.full(valid.shape, -1, dtype=np.intp), valid
    square = forcetorque[..., :3] ** 2
    score = square[..., 0] + square[..., 1] + square[..., 2]
    ranked = np.where(matched, score[:, None, :], -np.inf)
    if contact_id is None:
        slot = ranked.argmax(axis=-1)
    else:
        tied = matched & (ranked == ranked.max(axis=-1, keepdims=True))
        ids = np.broadcast_to(contact_id[:, None, :], matched.shape)
        first_id = np.min(ids, axis=-1, where=tied, keepdims=True, initial=np.iinfo(ids.dtype).max)
        slot = (tied & (ids == first_id)).argmax(axis=-1)
    return np.where(valid, slot, -1), valid
