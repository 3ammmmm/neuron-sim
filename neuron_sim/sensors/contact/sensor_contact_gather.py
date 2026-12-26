# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: gather batched fields by source id.
"""Read already selected contact records, without changing their coordinate frame."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_contact_gather",
    summary="Gather the fields of already selected contact records per environment and sensor.",
    reference=("gather",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def gather(valid, index, *fields):
    """Gather fields[env, slot, ...] into a tuple of fields[env, sensor, ...].

    valid and index have shape [env, sensor]. Invalid records are zero in
    each field's own dtype; their indices are ignored, even with no slots.
    """
    if valid.ndim != 2 or valid.dtype != np.bool_ or index.shape != valid.shape or index.dtype.kind not in 'iu':
        raise ValueError('expected a boolean valid flag and integer index per environment and sensor')
    env, sensor = np.nonzero(valid)
    slot = index[env, sensor]
    results = []
    for field in fields:
        if field.ndim < 2 or field.shape[:2] != (valid.shape[0], fields[0].shape[1]):
            raise ValueError('record fields must share environment and slot axes')
        if np.any(slot < 0) or np.any(slot >= field.shape[1]):
            raise IndexError('valid record index outside the slot axis')
        result = np.zeros((*valid.shape, *field.shape[2:]), dtype=field.dtype)
        result[env, sensor] = field[env, slot]
        results.append(result)
    return tuple(results)
