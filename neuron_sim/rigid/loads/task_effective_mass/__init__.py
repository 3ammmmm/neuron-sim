"""Batched directional mobility under ideal degree-of-freedom locks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="task_effective_mass",
    summary="Directional mobility and effective mass for a unit task load with runtime joint locks.",
    reference=("TaskEffectiveMass", "task_effective_mass"),
    kernel=("build", "TaskEffectiveMass", "BINDING", "emit", "bind", "task_effective_mass"),
    static=(),
    host=(),
    device_entry="task_effective_mass",
    status="simulator",
    internal=False,
)
