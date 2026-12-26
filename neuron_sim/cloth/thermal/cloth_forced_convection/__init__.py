"""Two-sided forced convection on moving cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_forced_convection",
    summary="Two-sided wind-driven convection heating or cooling of moving cloth triangles.",
    reference=("ClothForcedConvection", "cloth_forced_convection"),
    kernel=("build", "ClothForcedConvection", "BINDING", "emit", "cloth_forced_convection"),
    static=(),
    host=(),
    device_entry="cloth_forced_convection",
    status="simulator",
    internal=False,
)
