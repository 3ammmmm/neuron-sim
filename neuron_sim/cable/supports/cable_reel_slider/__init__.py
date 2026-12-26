"""Reeled cable: material lookup, spatial travel and two-sided impulse transfer."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_reel_slider",
    summary="Reeled cable: material lookup, spatial travel and two-sided impulse transfer.",
    reference=("CableReelSlider", "run"),
    kernel=("build", "CableReelSlider", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
