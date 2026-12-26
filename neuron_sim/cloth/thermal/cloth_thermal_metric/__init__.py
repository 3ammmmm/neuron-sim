"""Orthotropic cloth with a temperature-dependent stress-free metric."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_thermal_metric",
    summary="Membrane strain, stress and forces of orthotropic cloth measured against a thermally expanded rest metric.",
    reference=("ClothThermalMetric", "cloth_thermal_metric"),
    kernel=("build", "ClothThermalMetric", "BINDING", "emit", "prepare", "unpack", "cloth_thermal_metric"),
    static=(),
    host=(),
    device_entry="cloth_thermal_metric",
    status="simulator",
    internal=False,
)
