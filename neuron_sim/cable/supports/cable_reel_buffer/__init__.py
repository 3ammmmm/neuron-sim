"""Joint drum and slider projection on independent device lanes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_reel_buffer",
    summary="Joint drum and slider projection on independent device lanes.",
    reference=("CableReelBuffer", "run"),
    kernel=("build", "CableReelBuffer", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
