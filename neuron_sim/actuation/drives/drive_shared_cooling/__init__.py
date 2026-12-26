"""Implicit thermal step for drive windings that share heat sinks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_shared_cooling",
    summary="Backward Euler winding and shared heat-sink temperatures with thermal force derating.",
    reference=("SharedCoolingResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
