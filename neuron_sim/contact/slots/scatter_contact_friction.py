"""Write compact contact friction into an existing fixed-slot layout."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scatter_contact_friction",
    summary="Write compact contact friction rows into a copy of the fixed-slot friction field.",
    reference=("scatter_contact_friction",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def scatter_contact_friction(friction, record_to_slot, contact_friction):
    """Return a copy of the slot field with this frame's mapped C rows applied.

    friction[env, record] and contact_friction[env, slot] are five-vectors.
    A -1 in the record_to_slot of contact_group_slot_map denotes a dropped or padded record.
    Unclaimed slots retain their supplied layout values.
    """
    result = contact_friction.copy()
    env, record = np.nonzero(record_to_slot >= 0)
    result[env, record_to_slot[env, record]] = friction[env, record]
    return result
