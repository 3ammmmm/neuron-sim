"""Read the stored contact basis without compacting the caller's slot table."""

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fixed_slot_frame",
    summary="Gather the stored contact frame of each queried fixed slot inside the caller's kernel context.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, contact_frame, slot, valid):
    """Borrow [K,9] frames and [Q,1] slot IDs/flags; return an owned [Q,9] tile.

    Each valid ID addresses a physical slot in its environment. Invalid queries
    return zeros. Components are in MuJoCo order: normal, tangent 1, tangent 2.
    """
    if contact_frame.shape[1] != 9:
        raise ValueError('expected a complete 3x3 frame per slot')
    frame, = gather.emit(cx, valid, slot, contact_frame)
    return frame
