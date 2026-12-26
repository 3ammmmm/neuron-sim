"""Packed record ↔ fixed slot maps for one uncapped mixed-width group.

The uncapped multi-slot map assigns slots across the full static candidate intervals before
matching any records. Its single-candidate path therefore also applies
after a partially occupied multi-candidate interval.
"""

from neuron_sim.contact.slots.uncapped_multi_slot_maps import emit as emit
from neuron_sim.contact.slots.uncapped_multi_slot_maps import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mixed_width_group_map",
    summary="Map packed contact records to fixed slots and back for one uncapped mixed-width group.",
    reference=(),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    roles=("kernel",),
)
