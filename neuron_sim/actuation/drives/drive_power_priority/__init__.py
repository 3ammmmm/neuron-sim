"""Priority reservations and capped redistribution on independent supplies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_power_priority",
    summary="Priority power reservations and capped redistribution on shared drive supplies.",
    reference=("PriorityPowerResult", "run"),
    kernel=("build", "BINDING", "PowerSpec", "bind", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
