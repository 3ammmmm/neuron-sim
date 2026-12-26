"""Per-environment task velocities selected by id, with overlapping DoF group contributions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="task_velocity_view",
    summary="Select one task Jacobian per environment and reduce its velocity over overlapping DoF groups.",
    reference=("TaskVelocityView", "task_velocity_view"),
    kernel=("build", "BINDING", "TaskVelocityView", "bind", "emit", "ViewKernel", "task_velocity_view"),
    static=(),
    host=(),
    device_entry="task_velocity_view",
    status="simulator",
    internal=False,
)
