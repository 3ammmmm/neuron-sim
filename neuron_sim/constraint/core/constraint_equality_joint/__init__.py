"""One scalar equality constraint row per constrained joint or joint pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_equality_joint",
    summary="One scalar equality constraint row per constrained joint or joint pair.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "JointRows", "joint_rows"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
