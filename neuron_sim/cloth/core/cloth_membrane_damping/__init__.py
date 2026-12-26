"""Material damping of linear triangles in cloth coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_membrane_damping",
    summary="Viscous Green strain rate stress, forces and dissipation on linear cloth triangles.",
    reference=("ClothMembraneDamping", "cloth_membrane_damping"),
    kernel=("build", "ClothMembraneDamping", "BINDING", "emit", "cloth_membrane_damping"),
    static=(),
    host=(),
    device_entry="cloth_membrane_damping",
    status="simulator",
    internal=False,
)
