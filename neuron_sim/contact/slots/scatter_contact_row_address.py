"""Exchange dense C contact row addresses into fixed-slot order."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scatter_contact_row_address",
    summary="Gather dense contact constraint row starts into fixed-slot order, with -1 for empty slots.",
    reference=("scatter_contact_row_address",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def scatter_contact_row_address(efc_address, slot_to_record):
    """Return [env, slot] C row starts; empty slots and rowless contacts are -1."""
    result = np.full(slot_to_record.shape, -1, dtype=efc_address.dtype)
    env, slot = np.nonzero(slot_to_record >= 0)
    result[env, slot] = efc_address[env, slot_to_record[env, slot]]
    return result
