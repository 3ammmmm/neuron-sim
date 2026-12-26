"""Compose group-local contact identities without changing slot selection."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_group_slot_map",
    summary="Compose group-local contact identities into slot and record maps.",
    reference=("contact_group_slot_map",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_group_slot_map(ncon, nslot, groups):
    """Return (slot_to_record, record_to_slot) for a batch of dense C contact lists.

    Each group supplies (first_slot, slot_to_local, local_to_record). The two
    arrays are indexed by environment, then group slot or group record; their
    widths need not match. Slot ranges must be disjoint and each retained C
    record must occur exactly once per environment. A -1 slot is empty.
    The reverse table spans max(ncon), with -1 for dropped records and padding.
    """
    ncon = np.asarray(ncon)
    slot_to_record = np.full((len(ncon), nslot), -1, dtype=np.int32)
    record_to_slot = np.full((len(ncon), ncon.max(initial=0)), -1, dtype=np.int32)
    for first_slot, slot_to_local, local_to_record in groups:
        env, local_slot = np.nonzero(slot_to_local >= 0)
        slot = first_slot + local_slot
        record = local_to_record[env, slot_to_local[env, local_slot]]
        if np.any((record < 0) | (record >= ncon[env])):
            raise ValueError('retained slot has no original C record')
        slot_to_record[env, slot] = record
        record_to_slot[env, record] = slot
    return slot_to_record, record_to_slot
