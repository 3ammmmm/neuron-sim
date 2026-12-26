"""Metered MPM inlets that spawn particles and carry their mixed enthalpy."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermal_inlet",
    summary="Fused metering, particle allocation and calorimetry for fixed-capacity MPM inlets.",
    reference=("State", "Inlets", "Curves", "Result", "run"),
    kernel=("build", "ThermalKernel", "emit"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
