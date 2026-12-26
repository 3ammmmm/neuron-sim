"""Bounded drive parameter drift with winding current response."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_parameter_drift",
    summary="Bounded drive parameter drift and winding current response per frame.",
    reference=("DriveHistory", "DriftResult", "drive_parameter_drift"),
    kernel=("build", "BINDING", "DriveSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
