"""Point loads projected onto task Jacobians, with generalized forces and virtual power."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="task_wrench_view",
    summary="Select tasks at runtime, transport point loads and report generalized forces and power.",
    reference=("TaskWrenchView", "task_wrench_view"),
    kernel=("build", "TaskWrenchView", "BINDING", "emit", "execute_ops", "bind", "task_wrench_view"),
    static=(),
    host=(),
    device_entry="task_wrench_view",
    status="simulator",
    internal=False,
)
