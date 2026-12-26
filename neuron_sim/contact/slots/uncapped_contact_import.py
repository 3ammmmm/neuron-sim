"""Import packed records for one uncapped condim group."""

import numpy as np

from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="uncapped_contact_import",
    summary="Import the packed C contact records of one uncapped condim group into the fixed slots of a frame.",
    reference=("uncapped_contact_import",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def uncapped_contact_import(data, layout, dim, candidates, contacts):
    """Return (updated Data, C row addresses by slot) for the current frame.

    candidates contains batched active, dist, pos and frame arrays in static
    candidate order. contacts contains one packed field dictionary per env.
    Slots not claimed by this group are inactive in the returned frame.
    """
    record_to_slot, slot_to_record = mixed_width_slot_map(layout, dim, candidates, contacts)
    group = sorted(candidate for key, entries in layout.candidates.items() if key[2] == dim
                   for _, start, width in entries for candidate in range(start, start + width))
    candidate_ids = np.full_like(data.contact_cand, -1)
    candidate_ids[:, layout.contact_dim == dim] = group
    updated, address = contact_import_frame(data.replace(contact_cand=candidate_ids), contacts,
                                            slot_to_record, record_to_slot, layout.contact_dim)
    if contacts and 'solreffriction' in contacts[0]:
        friction_ref = data.contact_solreffriction.copy()
        for env, records in enumerate(contacts):
            slots = np.flatnonzero(slot_to_record[env] >= 0)
            friction_ref[env, slots] = records['solreffriction'][slot_to_record[env, slots]]
        updated = updated.replace(contact_solreffriction=friction_ref)
    return updated, address
