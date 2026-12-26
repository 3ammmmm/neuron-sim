"""Resident moving-screen loads for a fixed triangle topology."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_permeability",
    summary="Signed volume flow and residual screen loads on moving porous cloth triangles.",
    reference=("ClothPermeability", "cloth_permeability"),
    kernel=("build", "ClothPermeability", "BINDING", "emit", "cloth_permeability"),
    static=(),
    host=(),
    device_entry="cloth_permeability",
    status="simulator",
    internal=False,
)
