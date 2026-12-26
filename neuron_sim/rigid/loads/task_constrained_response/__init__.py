"""Directional mobility under supplied bilateral constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="task_constrained_response",
    summary="Directional mobility, effective mass and constraint forces under supplied bilateral constraints.",
    reference=("TaskResponse", "run"),
    kernel=("build", "TaskResponse", "BINDING", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
