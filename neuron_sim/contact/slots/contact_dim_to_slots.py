"""Exchange packed contact dimensions into fixed-slot order."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_dim_to_slots",
    summary="Gather packed contact dimensions into fixed-slot order, keeping layout values in empty slots.",
    reference=("contact_dim_to_slots",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_dim_to_slots(contact_dim, slot_to_record, layout_dim):
    """Gather [env, record] by the current [env, slot] map; holes keep layout_dim[slot]."""
    result = np.broadcast_to(layout_dim, slot_to_record.shape).astype(contact_dim.dtype, copy=True)
    env, slot = np.nonzero(slot_to_record >= 0)
    result[env, slot] = contact_dim[env, slot_to_record[env, slot]]
    return result
