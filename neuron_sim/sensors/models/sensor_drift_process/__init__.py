"""Exact batched Ornstein-Uhlenbeck sensor drift with sample-and-hold readings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_drift_process",
    summary="Exact batched Ornstein-Uhlenbeck sensor drift with sample-and-hold readings.",
    reference=("sensor_drift_process",),
    kernel=("build", "BINDING", "DriftSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
