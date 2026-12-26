"""Explicit scalar drives: delayed commands, motor curves and small network drives."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="explicit_actuator",
    summary="Explicit scalar drives with command delay, a motor curve or a small network per actuator.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("BINDING", "KEY", "STAGES", "Motor", "MLP", "Channel", "Port", "DriveExtension", "ports", "sizes"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
