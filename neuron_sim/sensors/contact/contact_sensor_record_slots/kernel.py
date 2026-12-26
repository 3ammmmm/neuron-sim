# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: batched REDUCE_NONE slot mapping.
"""Handwritten NKI emitter for the reference's ordered, non-reducing slot mapping."""

import nki.language as nl


def emit(cx, record_id, matched, capacity):
    """Borrow int32 [K,1] IDs and a [1,K] match row; return owned int32 [capacity,1] IDs and 0/1 flags."""
    count, width = record_id.shape
    if width != 1 or cx.dtypes[record_id.slot] != nl.int32 or matched.shape != (1, count):
        raise ValueError('expected int32 record_id[K,1] and matched[1,K]')
    if capacity < 0:
        raise ValueError('negative sensor capacity')
    source = cx.temp(capacity, 1, nl.int32)
    valid = cx.temp(capacity, 1, nl.int32)
    if not capacity:
        return source, valid
    cx.issue('fill', source, source, -1)
    cx.issue('fill', valid, valid, 0)
    for record in range(count):
        carry = matched.cols(record)
        for slot in range(min(record + 1, capacity)):
            occupied = valid.rows(slot, 1)
            passed = cx.binary('mul', carry, occupied)
            take = cx.binary('sub', carry, passed)
            cx.issue('copy_if', source.rows(slot, 1), record_id.rows(record, 1), take)
            cx.issue('add', occupied, occupied, take)
            cx.release(take)
            if slot:
                cx.release(carry)
            carry = passed
        cx.release(carry)
    return source, valid
