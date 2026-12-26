"""Read fixed-slot constraint row addresses in original C contact order."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_rowadr_to_dense",
    summary="Gather fixed-slot constraint row addresses into original C contact order, with -1 for unmapped records.",
    reference=("contact_rowadr_to_dense",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_rowadr_to_dense(efc_address, record_to_slot):
    """Gather [env, record] starts; unmapped records and batch padding stay -1."""
    dense = np.full(record_to_slot.shape, -1, dtype=efc_address.dtype)
    env, record = np.nonzero(record_to_slot >= 0)
    dense[env, record] = efc_address[env, record_to_slot[env, record]]
    return dense
