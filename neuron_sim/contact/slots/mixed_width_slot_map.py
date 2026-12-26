"""Batched packed-record exchange for one uncapped contact group."""

import numpy as np

from neuron_sim.contact.slots.multirecord_slot_map import multirecord_slot_map
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mixed_width_slot_map",
    summary="Map the packed C contact records of every environment to absolute slots of one uncapped group and back.",
    reference=("mixed_width_slot_map",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def mixed_width_slot_map(layout, dim, candidates, contacts):
    """Map packed rows to absolute slots and back, padding both maps with -1.

    Candidate fields (active, pos, dist, frame) have leading axes (env, candidate).
    contacts[env] is a multirecord_slot_map record dictionary in that environment's packed order.
    """
    nenv = len(contacts)
    if any(len(values) != nenv for values in candidates.values()):
        raise ValueError('candidate and contact environment counts differ')
    capacity = max((len(records['dim']) for records in contacts), default=0)
    to_slot = np.full((nenv, capacity), -1, dtype=np.int32)
    to_record = np.full((nenv, layout.ncon_max), -1, dtype=np.int32)
    for env, records in enumerate(contacts):
        points = {field: values[env] for field, values in candidates.items()}
        to_slot[env, :len(records['dim'])], to_record[env] = multirecord_slot_map(layout, dim, points, records)
    return to_slot, to_record
