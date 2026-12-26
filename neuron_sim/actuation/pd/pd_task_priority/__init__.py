"""Batched hierarchical implicit PD with persistent joint force stops."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_task_priority",
    summary="Hierarchical implicit task PD where earlier priorities keep their velocities and force stops persist.",
    reference=("PriorityResult", "step"),
    kernel=("build", "BINDING", "PriorityResult", "execute_ops", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
