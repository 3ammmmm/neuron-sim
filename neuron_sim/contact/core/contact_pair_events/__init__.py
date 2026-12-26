"""Batch contact lifetimes per geometry pair from compacted contact records."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_pair_events",
    summary="Start, stay and end events with durations and impulses for each contacting geometry pair.",
    reference=("PairEvent", "ContactFrame", "contact_pair_events"),
    kernel=("build", "BINDING", "PairEvent", "ContactFrame", "EventSpec", "bind", "unpack", "emit",
            "contact_pair_events"),
    static=(),
    host=(),
    device_entry="contact_pair_events",
    status="simulator",
    internal=False,
)
