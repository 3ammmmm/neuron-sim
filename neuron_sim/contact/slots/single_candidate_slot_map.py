import numpy as np

from neuron_sim.contact.slots.single_candidate_lookup import candidate_position
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import ContactLayout

OPERATOR = Operator(
    name="single_candidate_slot_map",
    summary="Map one condim group's packed C contact records to absolute fixed slots and back.",
    reference=(),
    kernel=(),
    static=(),
    host=("single_candidate_slot_map",),
    device_entry=None,
    status="reference",
    internal=True,
)


def single_candidate_slot_map(layout: ContactLayout, dim: int, contact_geom, ncon) -> tuple[np.ndarray, np.ndarray]:
    """Map one group's packed C records to absolute slots and back, using -1 for holes.

    contact_geom[env, :ncon[env], :] must contain only records of this dim.
    The forward table spans the packed buffer; the inverse spans layout.ncon_max.
    """
    contact_geom = np.asarray(contact_geom)
    ncon = np.asarray(ncon)
    if contact_geom.ndim != 3 or contact_geom.shape[2] != 2 or not np.issubdtype(contact_geom.dtype, np.integer):
        raise ValueError('expected integer geom pairs of shape (nenv, capacity, 2)')
    nenv, capacity, _ = contact_geom.shape
    if ncon.shape != (nenv,) or not np.issubdtype(ncon.dtype, np.integer) or np.any((ncon < 0) | (ncon > capacity)):
        raise ValueError('expected one valid contact count per environment')

    slots = {}
    for first, second, group_dim in layout.candidates:
        if group_dim == dim:
            position = candidate_position(layout, first, second, dim)
            if position is None:
                raise ValueError('expected an uncapped group of unique single-candidate pairs')
            slots[first, second] = slot_of_candidate(layout, dim, position)

    record_to_slot = np.full((nenv, capacity), -1, dtype=np.int32)
    slot_to_record = np.full((nenv, layout.ncon_max), -1, dtype=np.int32)
    for env, count in enumerate(ncon):
        for record, pair in enumerate(contact_geom[env, :count]):
            slot = slots.get(tuple(sorted(pair)))
            if slot is None or slot_to_record[env, slot] != -1:
                raise ValueError(f'unknown or repeated contact identity at environment {env}, record {record}')
            record_to_slot[env, record] = slot
            slot_to_record[env, slot] = record
    return record_to_slot, slot_to_record
