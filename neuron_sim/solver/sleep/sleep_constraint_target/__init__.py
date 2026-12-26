"""Island wake on changes to identity-keyed constraint targets."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_constraint_target",
    summary="Commit identity-keyed constraint targets and wake the islands their changed endpoints touch.",
    reference=("ConstraintTargets", "TargetWake", "run"),
    kernel=("build", "BINDING", "TargetWake", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
