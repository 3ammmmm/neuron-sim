"""Drive command history and the wake of sleeping bodies whose island a changed drive reaches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_wakeup",
    summary="Commit drive command history and wake sleeping islands that a changed drive acts on.",
    reference=("DriveWakeup", "run"),
    kernel=("build", "DriveWakeup", "BINDING", "Spec", "emit", "bind", "unbind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
