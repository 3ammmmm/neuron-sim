"""Budgeted direct lights for world-space draw instances."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="instance_light_budget",
    summary="Budgeted direct light selection for world-space draw instances.",
    reference=("LightHistory", "InstanceLightBudget", "instance_light_budget"),
    kernel=("build", "BINDING", "LightHistory", "InstanceLightBudget", "BudgetSpec", "bind", "emit", "result",
            "instance_light_budget"),
    static=(),
    host=(),
    device_entry="instance_light_budget",
    status="simulator",
    internal=False,
)
