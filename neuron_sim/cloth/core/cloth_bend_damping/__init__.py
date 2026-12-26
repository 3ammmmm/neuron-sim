"""Viscous bending on ordered pairs of cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_bend_damping",
    summary="Viscous bending moments and forces on ordered pairs of cloth triangles.",
    reference=("ClothBendDamping", "cloth_bend_damping"),
    kernel=("build", "ClothBendDamping", "BINDING", "emit", "cloth_bend_damping"),
    static=(),
    host=(),
    device_entry="cloth_bend_damping",
    status="simulator",
    internal=False,
)
