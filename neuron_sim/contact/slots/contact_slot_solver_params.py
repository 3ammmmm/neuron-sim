"""Scatter compact C solver parameters into the supplied fixed-slot fields."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_slot_solver_params",
    summary="Scatter compact contact solref and solimp rows into copies of the fixed-slot fields.",
    reference=("scatter_contact_solver_params",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def scatter_contact_solver_params(solref, solimp, record_to_slot, contact_solref, contact_solimp):
    """Return slot-field copies; dropped and padded records (-1) write nothing."""
    ref_slots = contact_solref.copy()
    imp_slots = contact_solimp.copy()
    env, record = np.nonzero(record_to_slot >= 0)
    slot = record_to_slot[env, record]
    ref_slots[env, slot] = solref[env, record]
    imp_slots[env, slot] = solimp[env, record]
    return ref_slots, imp_slots
