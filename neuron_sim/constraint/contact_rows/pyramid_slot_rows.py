# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed-slot writes.
"""Expand fixed pyramidal contact slots at their supplied row addresses."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.constraint.contact_rows.pyramid_row_pair.reference import pyramid_row_pair

OPERATOR = Operator(
    name="pyramid_slot_rows",
    summary="Expand fixed pyramidal contact slots at their supplied row addresses.",
    reference=("pyramid_slot_rows",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def pyramid_slot_rows(contact_dim, efc_address, axis_jac, contact_friction, efc_J):
    """Return a copy of efc_J, replacing only addressed pyramidal rows.

    dim and address are [env, slot]; a negative address denotes no rows.
    Axis Jacobians are [env, slot, axis, nv], translations then rotations in
    contact-frame order. Friction has one coefficient per non-normal axis.
    """
    rows = efc_J.copy()
    for axis in range(1, axis_jac.shape[2]):
        env, slot = np.nonzero((efc_address >= 0) & (contact_dim > axis))
        start = efc_address[env, slot] + 2 * (axis - 1)
        pair = pyramid_row_pair(axis_jac[env, slot, 0], axis_jac[env, slot, axis],
                                contact_friction[env, slot, axis - 1])
        rows[env[:, None], start[:, None] + np.arange(2)] = pair
    return rows
