"""Thermal cable loads with static connectivity and runtime temperature history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_thermal_strain",
    summary="Thermal cable loads with static connectivity and runtime temperature history.",
    reference=("CableThermalStrain", "run"),
    kernel=("build", "CableThermalStrain", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
