"""Per-joint mechanical power and accumulated episode work."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="joint_work_ledger",
    summary="Accumulate per-joint actuator, passive and applied power into signed episode work.",
    reference=("JointWork", "LedgerResult", "joint_work_ledger"),
    kernel=("build", "JointWork", "LedgerResult", "BINDING", "emit", "joint_work_ledger", "run"),
    static=(),
    host=(),
    device_entry="joint_work_ledger",
    status="simulator",
    internal=False,
)
