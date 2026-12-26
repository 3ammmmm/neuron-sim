"""Layered orthotropic triangles with integrated edge curvature."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_laminate",
    summary="Layered orthotropic membrane and bending response of cloth triangles with edge curvature.",
    reference=("Laminate", "ClothLaminate", "laminate_response", "cloth_laminate"),
    kernel=("build", "Laminate", "ClothLaminate", "Mesh", "BINDING", "emit", "bind", "cloth_laminate"),
    static=(),
    host=(),
    device_entry="cloth_laminate",
    status="simulator",
    internal=False,
)
