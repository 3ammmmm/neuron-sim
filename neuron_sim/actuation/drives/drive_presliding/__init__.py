"""Batched presliding friction at the actuator side of a transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_presliding",
    summary="One constant-speed step of presliding drive friction with a Stribeck limit and viscous drag.",
    reference=("PreslidingResult", "run"),
    kernel=("build", "BINDING", "DriveSpec", "PreslidingResult", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
