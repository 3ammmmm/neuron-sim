"""Membrane damping work converted to nodal heat and a thermal rest metric."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_dissipation_heat",
    summary="Converts cloth membrane damping work to nodal heat and updates the thermal rest metric.",
    reference=("ClothDissipationHeat", "cloth_dissipation_heat"),
    kernel=("build", "ClothDissipationHeat", "BINDING", "emit", "cloth_dissipation_heat"),
    static=(),
    host=(),
    device_entry="cloth_dissipation_heat",
    status="simulator",
    internal=False,
)
