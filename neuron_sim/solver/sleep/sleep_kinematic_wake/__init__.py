"""Point attachments from prescribed supports to dynamic sleep islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_kinematic_wake",
    summary="Wake dynamic sleep islands from the motion of points attached to prescribed supports.",
    reference=("KinematicWake", "run"),
    kernel=("build", "BINDING", "Spec", "KinematicWake", "bind", "run", "emit"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
