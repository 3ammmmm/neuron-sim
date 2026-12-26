"""Reversible through-thickness thermal bending of orthotropic cloth."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_thermal_bend",
    summary="Hinge bending of orthotropic cloth driven by the top-to-bottom temperature difference.",
    reference=("ClothThermalBend", "cloth_thermal_bend"),
    kernel=("build", "ClothThermalBend", "BINDING", "emit", "cloth_thermal_bend"),
    static=(),
    host=(),
    device_entry="cloth_thermal_bend",
    status="simulator",
    internal=False,
)
