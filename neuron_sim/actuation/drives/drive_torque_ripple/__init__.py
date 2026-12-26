"""Motor cogging and current ripple torque with transmitted shaft work."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_torque_ripple",
    summary="Periodic cogging and current ripple torque with transmitted load and signed shaft work.",
    reference=("TorqueRippleResult", "run"),
    kernel=("build", "BINDING", "TorqueRippleResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
