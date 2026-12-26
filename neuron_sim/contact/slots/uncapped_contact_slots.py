from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import ContactLayout

OPERATOR = Operator(
    name="uncapped_contact_slots",
    summary="Find the fixed contact slot of a candidate position in an uncapped condim group.",
    reference=(),
    kernel=(),
    static=(),
    host=("slot_of_candidate",),
    device_entry=None,
    status="reference",
    internal=True,
)


def slot_of_candidate(layout: ContactLayout, dim: int, candidate_position: int) -> int:
    """Return the slot for a zero-based position (including holes) in an uncapped condim group."""
    start = int(layout.contact_dim.searchsorted(dim))
    slot = start + candidate_position
    if candidate_position < 0 or slot >= layout.ncon_max or layout.contact_dim[slot] != dim:
        raise IndexError((dim, candidate_position))
    return slot
