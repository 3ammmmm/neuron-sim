"""Implicit heat exchange between rigid, cloth and cable nodes through shared junctions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rigid_cloth_cable_heat",
    summary="Backward Euler heat exchange through rigid, cloth and cable junctions.",
    reference=("ThermalSide", "RigidClothCableHeat", "rigid_cloth_cable_heat"),
    kernel=("build", "SIDES", "STATES", "BINDING", "ThermalSide", "RigidClothCableHeat", "emit",
            "rigid_cloth_cable_heat", "run"),
    static=(),
    host=(),
    device_entry="rigid_cloth_cable_heat",
    status="simulator",
    internal=False,
)
