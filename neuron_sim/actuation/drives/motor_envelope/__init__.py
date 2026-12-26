"""Batched shaft torque limits for a fixed transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="motor_envelope",
    summary="Torque-speed limits of batched motors applied through a fixed transmission.",
    reference=("MotorResult", "run"),
    kernel=("build", "BINDING", "MotorResult", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
