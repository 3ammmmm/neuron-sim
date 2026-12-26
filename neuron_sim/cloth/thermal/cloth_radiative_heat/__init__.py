"""Two-sided grey-body radiation on linear cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_radiative_heat",
    summary="Two-sided grey-body radiation between cloth triangles and their surroundings, deposited at the nodes.",
    reference=("ClothRadiativeHeat", "cloth_radiative_heat"),
    kernel=("build", "ClothRadiativeHeat", "BINDING", "emit", "cloth_radiative_heat"),
    static=(),
    host=(),
    device_entry="cloth_radiative_heat",
    status="simulator",
    internal=False,
)
