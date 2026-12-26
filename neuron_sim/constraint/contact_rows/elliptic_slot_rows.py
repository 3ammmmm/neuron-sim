# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed slots.

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="elliptic_slot_rows",
    summary="Write elliptic contact constraint Jacobian rows at fixed contact slots.",
    reference=("elliptic_slot_rows",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def elliptic_slot_rows(efc_J, contact_frame, contact_dim, efc_address, valid, jacp1, jacr1, jacp2, jacr2):
    """Return updated rows; point Jacobians are (env, slot, nv, xyz) in contact geom order."""
    result = efc_J.copy()
    live = valid & (efc_address >= 0)
    for offset, first, second in ((0, jacp1, jacp2), (3, jacr1, jacr2)):
        env, slot, axis = np.nonzero(live[..., None] & (offset + np.arange(3) < contact_dim[..., None]))
        direction = contact_frame[env, slot, axis]
        relative = second[env, slot] - first[env, slot]
        result[env, efc_address[env, slot] + offset + axis] = np.einsum('ij,ikj->ik', direction, relative)
    return result
