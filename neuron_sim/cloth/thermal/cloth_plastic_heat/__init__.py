"""Perfect plasticity on cloth triangles with local heat deposition."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_plastic_heat",
    summary="Perfectly plastic strain flow on cloth triangles that deposits plastic work as nodal heat.",
    reference=("ClothPlasticHeat", "cloth_plastic_heat"),
    kernel=("build", "ClothPlasticHeat", "BINDING", "emit", "cloth_plastic_heat"),
    static=(),
    host=(),
    device_entry="cloth_plastic_heat",
    status="simulator",
    internal=False,
)
