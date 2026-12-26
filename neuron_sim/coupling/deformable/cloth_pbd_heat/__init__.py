"""Explicit heat exchange between cloth and PBD material points on bound triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_pbd_heat",
    summary="Explicit heat exchange between cloth and PBD nodes through bound triangle pairs.",
    reference=("ThermalNodes", "ThermalStep", "ClothPbdHeat", "cloth_pbd_heat"),
    kernel=("build", "ThermalNodes", "ThermalStep", "ClothPbdHeat", "SIDES", "BINDING", "emit", "cloth_pbd_heat"),
    static=(),
    host=(),
    device_entry="cloth_pbd_heat",
    status="simulator",
    internal=False,
)
