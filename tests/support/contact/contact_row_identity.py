"""Exchange packed constraint identities using the mixed slot layout of one frame."""

import numpy as np

from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import


def contact_row_identity(data, layout, fixed_dim, capped_dim, candidates, contacts, efc_type, efc_id):
    """Return updated slots, their C first-row addresses, and ids in original row order.

    contacts contains untruncated records per environment; efc_type and efc_id
    are the same frame's [env, row] C tables (pad missing rows with -1).
    A dropped contact has no slot, so its rows receive id -1.
    """
    data, address = uncapped_contact_import(data, layout, fixed_dim, candidates, contacts)
    capped = np.flatnonzero(layout.contact_dim == capped_dim)
    data, address = capped_contact_import(data, contacts, capped[0] if capped.size else 0,
                                          capped.size, capped_dim, address)

    width = max((len(records['dim']) for records in contacts), default=0)
    record_to_slot = np.full((data.nenv, width), -1, dtype=np.int32)
    env, slot = np.nonzero(address >= 0)
    record = efc_id[env, address[env, slot]]
    record_to_slot[env, record] = slot
    return data, address, contact_row_id_exchange(efc_type, efc_id, record_to_slot)
