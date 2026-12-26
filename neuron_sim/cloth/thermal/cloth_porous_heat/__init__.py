"""Pressure-driven heat transport across porous cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_porous_heat",
    summary="Heat exchange between cloth nodes and air driven through porous triangles by a pressure jump.",
    reference=("ClothPorousHeat", "cloth_porous_heat"),
    kernel=("build", "ClothPorousHeat", "BINDING", "emit", "cloth_porous_heat"),
    static=(),
    host=(),
    device_entry="cloth_porous_heat",
    status="simulator",
    internal=False,
)
