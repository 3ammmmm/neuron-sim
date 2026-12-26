"""Two-sided limit margins and predicted violations for selected scalar joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_joint_margins",
    summary="Report limit margins, approach speeds and predicted violations of hinge and slide joints.",
    reference=("JointMargins", "run"),
    kernel=("build", "JointMargins", "BINDING", "Inputs", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
