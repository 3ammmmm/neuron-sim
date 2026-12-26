"""Gather fixed-slot friction in compact C contact order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_friction_to_dense",
    summary="Gather fixed-slot contact friction into compact C contact order per environment.",
    reference=("contact_friction_to_dense",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def contact_friction_to_dense(contact_friction, record_to_slot):
    """Return one (retained contacts, 5) array per environment.

    record_to_slot is the current frame's second table from contact_group_slot_map.
    Dropped C records and batch padding have no source slot and are omitted.
    """
    return tuple(field[slots[slots >= 0]]
                 for field, slots in zip(contact_friction, record_to_slot, strict=True))
