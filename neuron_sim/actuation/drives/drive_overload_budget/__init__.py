"""Per-drive squared-current overload reserve."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_overload_budget",
    summary="Per-drive current limit from a squared-current overload reserve.",
    reference=("OverloadBudgetResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("m", "budget.shape[1]"),),
)
