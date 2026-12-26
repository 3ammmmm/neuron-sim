"""Exchange compact C contact inclusion margins into fixed slots."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_margin_to_slots",
    summary="Gather compact contact inclusion margins into fixed slots, with zero in unclaimed slots.",
    reference=("contact_margin_to_slots",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_margin_to_slots(includemargin, slot_to_record):
    """Gather this frame's [env, record] margins; unclaimed slots are zero."""
    result = np.zeros(slot_to_record.shape, dtype=includemargin.dtype)
    env, slot = np.nonzero(slot_to_record >= 0)
    result[env, slot] = includemargin[env, slot_to_record[env, slot]]
    return result
