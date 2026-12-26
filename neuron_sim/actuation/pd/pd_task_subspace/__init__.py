"""Implicit endpoint PD on a per-step selection of task-frame axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_task_subspace",
    summary="Frozen-Jacobian implicit endpoint PD on a runtime selection of task-frame axes.",
    reference=("SubspaceResult", "step"),
    kernel=("build", "SubspaceResult", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
