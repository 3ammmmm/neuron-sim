"""One ordered mixed joint sweep and a single maximal COM state commit."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_joint_step",
    summary="One ordered mixed joint sweep and a single maximal COM state commit.",
    reference=("JointStepResult", "run", "advance"),
    kernel=("build", "JointStepResult", "emit", "run"),
    static=("STAGES", "BINDING", "Joint", "Sweep"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
