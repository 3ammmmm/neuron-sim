"""Static closed shells with dynamic pressure loads on resident float32 tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_pressure",
    summary="Volume-dependent internal pressure loads on closed, oriented cloth chambers.",
    reference=("ClothPressure", "cloth_pressure"),
    kernel=("build", "ClothPressure", "BINDING", "Topology", "bind", "emit", "cloth_pressure"),
    static=(),
    host=(),
    device_entry="cloth_pressure",
    status="simulator",
    internal=False,
)
