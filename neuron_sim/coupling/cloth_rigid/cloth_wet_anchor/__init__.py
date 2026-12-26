"""Wet membrane prediction followed by two-way moving attachments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_wet_anchor",
    summary="Wet membrane prediction followed by two-way moving attachments to rigid bodies.",
    reference=("ClothWetAnchor", "cloth_wet_anchor", "run"),
    kernel=("build", "ClothWetAnchor", "emit", "cloth_wet_anchor", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
