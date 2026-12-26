"""Per-request generalized-force budgets gathered from full DOF tables."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_force_budget",
    summary="Gather signed generalized-force terms per requested DOF with masked sums and residual.",
    reference=("SOURCES", "ForceBudget", "view_force_budget"),
    kernel=("build", "SOURCES", "BINDING", "ForceBudget", "emit", "view_force_budget"),
    static=(),
    host=(),
    device_entry="view_force_budget",
    status="simulator",
    internal=False,
)
