"""Per-environment sample-and-hold control on a tick clock."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="control_clock",
    summary="Per-environment sample-and-hold control with period, pause, termination and reset.",
    reference=("ClockState", "ClockResult", "control_clock"),
    kernel=("build", "BINDING", "ClockState", "ClockResult", "emit", "execute_ops", "control_clock"),
    static=(),
    host=(),
    device_entry="control_clock",
    status="simulator",
    internal=False,
)
