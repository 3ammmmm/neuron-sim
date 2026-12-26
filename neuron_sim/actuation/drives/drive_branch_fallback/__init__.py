"""Weighted torque sharing between parallel drive branches on independent shafts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_branch_fallback",
    summary="Weighted torque sharing between parallel branches with runtime branch availability and recovery.",
    reference=("BranchResult", "run"),
    kernel=("build", "BINDING", "Frame", "BranchResult", "emit", "frame", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
