"""Directional bending across paired material triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_directional_bend",
    summary="Warp and weft weighted hinge bending across paired material triangles.",
    reference=("ClothDirectionalBend", "cloth_directional_bend"),
    kernel=("build", "ClothDirectionalBend", "BINDING", "emit", "cloth_directional_bend"),
    static=(),
    host=(),
    device_entry="cloth_directional_bend",
    status="simulator",
    internal=False,
)
