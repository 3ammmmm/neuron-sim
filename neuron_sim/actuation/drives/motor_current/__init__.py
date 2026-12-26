"""Constant-speed DC motor winding dynamics for a batched transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="motor_current",
    summary="DC motor winding current step with runtime circuit parameters and current history.",
    reference=("MotorCurrentResult", "run"),
    kernel=("build", "MotorCurrentResult", "BINDING", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
