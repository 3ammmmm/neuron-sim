"""Explicit heat exchange through weighted cloth/cable junctions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_cable_heat",
    summary="Explicit heat exchange through weighted cloth/cable junctions.",
    reference=("ThermalSide", "ClothCableHeat", "cloth_cable_heat"),
    kernel=("build", "ThermalSide", "ClothCableHeat", "Model", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
