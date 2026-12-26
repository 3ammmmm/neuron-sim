"""Reversal-based thermal wear and current derating for drive arrays."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_thermal_cycles",
    summary="Thermal excursion counting, cumulative wear damage and current derating per actuator.",
    reference=("CycleHistory", "ThermalCycleResult", "run"),
    kernel=("build", "BINDING", "pack", "unpack", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
