"""Static write indices for an uncapped condim group in a caller's tile context."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="uncapped_contact_slot_indices",
    summary="Write one candidate row into its fixed slot of an uncapped condim group, keeping inactive lanes.",
    reference=(),
    kernel=("slot_index", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def slot_index(group_start: int, candidate_position: int) -> int:
    """Both offsets are static; candidate_position counts holes within the group."""
    if group_start < 0 or candidate_position < 0:
        raise IndexError((group_start, candidate_position))
    return group_start + candidate_position


def emit(cx, slots, group_start, candidate_position, payload, active):
    """Write one candidate row, preserving the previous value in inactive lanes."""
    row = slots.rows(slot_index(group_start, candidate_position), 1)
    cx.issue('copy_if', row, payload, active)
