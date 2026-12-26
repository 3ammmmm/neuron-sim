"""Read complete impedance records from caller-owned fixed contact slots."""

import nki.language as nl

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fixed_slot_solimp",
    summary="Read five-component contact solimp records from caller-supplied fixed slots.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, slot, valid, contact_solimp):
    """Borrow [Q,1] slot IDs/flags and [K,5] records; return owned [Q,5].

    A valid ID is a physical row, counting holes, not an active-contact ordinal.
    Invalid queries return zeros without reading their supplied row.
    """
    if contact_solimp.shape[1] != 5 or cx.dtypes[contact_solimp.slot] != nl.float32:
        raise ValueError('expected five float32 solimp components per slot')
    result, = gather.emit(cx, valid, slot, contact_solimp)
    return result
