"""Refresh a resident uncapped contact group from this frame's candidate bits."""

import nki.language as nl

from neuron_sim.contact.slots.uncapped_contact_slot_indices import slot_index
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="refresh_fixed_slots",
    summary="Refresh the fixed slots and count of one resident uncapped contact group from candidate bits.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, group_start, candidates, candidate_valid, source, valid, count):
    """Write (-1, 0) or (candidate, 1) per fixed slot, plus this group's count.

    candidates lists global indices in static group order, including holes.
    All fields are resident int32 column tiles; candidate_valid contains 0/1.
    Slots outside this group and contact record payloads are not touched.
    """
    cx.issue('fill', count, count, 0)
    if len(candidates) == 0:
        return
    group_source = source.rows(group_start, len(candidates))
    cx.issue('fill', group_source, group_source, -1)
    owner = cx.temp(1, 1, nl.int32)
    for local, candidate in enumerate(candidates):
        slot = slot_index(group_start, local)
        bit = candidate_valid.rows(candidate, 1)
        cx.issue('copy', valid.rows(slot, 1), bit)
        cx.issue('fill', owner, owner, int(candidate))
        cx.issue('copy_if', source.rows(slot, 1), owner, bit)
        cx.issue('add', count, count, bit)
    cx.release(owner)
