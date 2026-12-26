"""Tangential deformation of independent, ordered triangle faces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="surface_triangle_deformation",
    summary="Tangential deformation of independent, ordered triangle faces.",
    reference=("TriangleDeformation", "surface_triangle_deformation"),
    kernel=("build", "TriangleDeformation", "BINDING", "emit", "surface_triangle_deformation"),
    static=(),
    host=(),
    device_entry="surface_triangle_deformation",
    status="simulator",
    internal=False,
)
