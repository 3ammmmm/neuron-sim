"""Temperature-shifted generalized Maxwell membrane on material triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_thermal_relaxation",
    summary="Temperature-shifted generalized Maxwell relaxation of cloth membrane stress on material triangles.",
    reference=("ClothThermalRelaxation", "cloth_thermal_relaxation"),
    kernel=("build", "ClothThermalRelaxation", "BINDING", "emit", "cloth_thermal_relaxation"),
    static=(),
    host=(),
    device_entry="cloth_thermal_relaxation",
    status="simulator",
    internal=False,
)
