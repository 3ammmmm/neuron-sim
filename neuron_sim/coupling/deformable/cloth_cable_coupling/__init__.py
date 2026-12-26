"""Compliant spring and dashpot links between cloth triangles and cable segments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_cable_coupling",
    summary="Compliant spring and dashpot links between cloth triangles and cable segments.",
    reference=("CoupledSide", "ClothCableCoupling", "cloth_cable_coupling"),
    kernel=("build", "CoupledSide", "ClothCableCoupling", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
