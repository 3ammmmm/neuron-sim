"""Finish preassembled constraint rows using this frame's elliptic contact slot parameters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="elliptic_slot_finish",
    summary="Finish preassembled rows using this frame's elliptic contact slot parameters.",
    reference=("elliptic_slot_finish",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
