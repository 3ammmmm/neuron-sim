"""Read retained fixed-slot geometry in the current frame's C record order."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gather_contact_geometry",
    summary="Read the retained fixed-slot contact geometry of each environment in C record order.",
    reference=("gather_contact_geometry",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def gather_contact_geometry(data, slot_to_record, record_to_slot):
    """Return one dense field dictionary per environment, without dropped rows or padding.

    Supply both tables from contact_group_slot_map for this batch. The leading
    length of each returned contact_* array is the retained contact count.
    """
    active = data.contact_cand >= 0
    if not np.array_equal(slot_to_record >= 0, active) or record_to_slot.shape[0] != len(active):
        raise ValueError('slot map disagrees with active slots')
    env, row = np.nonzero(record_to_slot >= 0)
    slot = record_to_slot[env, row]
    if (len(slot) != np.count_nonzero(active) or np.any(slot >= active.shape[1])
            or not np.array_equal(slot_to_record[env, slot], row)):
        raise ValueError('contact maps are not inverses')

    retained = (slots[slots >= 0] for slots in record_to_slot)
    return tuple({name: getattr(data, name)[index, slots]
                  for name in ('contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')}
                 for index, slots in enumerate(retained))
