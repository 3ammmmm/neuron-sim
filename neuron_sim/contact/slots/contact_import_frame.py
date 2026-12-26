"""Import one packed contact frame into an existing slot layout."""

import numpy as np

from neuron_sim.contact.slots.contact_dim_to_slots import contact_dim_to_slots
from neuron_sim.contact.slots.contact_margin_to_slots import contact_margin_to_slots
from neuron_sim.contact.slots.contact_slot_solver_params import scatter_contact_solver_params
from neuron_sim.contact.slots.scatter_contact_friction import scatter_contact_friction
from neuron_sim.contact.slots.scatter_contact_geometry.reference import scatter_contact_geometry
from neuron_sim.contact.slots.scatter_contact_row_address import scatter_contact_row_address
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_import_frame",
    summary="Import one packed contact frame into an existing fixed-slot layout and return slot row addresses.",
    reference=("contact_import_frame",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_import_frame(data, contacts, slot_to_record, record_to_slot, layout_dim):
    """Return (updated Data, C efc_address by slot), without modifying the inputs.

    contacts holds one dict of C-order field arrays per environment. Supply both
    maps from this frame's contact_group_slot_map and the static layout_dim.
    data supplies candidate IDs at mapped slots and base values at empty slots.
    """
    def packed(field):
        first = contacts[0][field]
        dtype = data.dtype if first.dtype.kind == 'f' else first.dtype
        result = np.empty((*record_to_slot.shape, *first.shape[1:]), dtype=dtype)
        for env, records in enumerate(contacts):
            values = records[field]
            result[env, :len(values)] = values
        return result

    geometry = scatter_contact_geometry(data, contacts, slot_to_record)
    if not len(contacts):
        return geometry, np.empty_like(slot_to_record)
    friction = scatter_contact_friction(packed('friction'), record_to_slot, data.contact_friction)
    solref, solimp = scatter_contact_solver_params(packed('solref'), packed('solimp'), record_to_slot,
                                                  data.contact_solref, data.contact_solimp)
    updated = geometry.replace(contact_friction=friction, contact_solref=solref, contact_solimp=solimp,
                               contact_includemargin=contact_margin_to_slots(packed('includemargin'), slot_to_record),
                               contact_dim=contact_dim_to_slots(packed('dim'), slot_to_record, layout_dim))
    return updated, scatter_contact_row_address(packed('efc_address'), slot_to_record)
