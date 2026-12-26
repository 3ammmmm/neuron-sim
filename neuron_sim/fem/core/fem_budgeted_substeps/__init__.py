"""Adaptive StVK substeps under a fixed round budget."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_budgeted_substeps",
    summary="Advance tetrahedral StVK nodes in at most a fixed number of wave-limited substeps.",
    reference=("FemBudgetedSubsteps", "fem_budgeted_substeps"),
    kernel=("build", "FemBudgetedSubsteps", "emit", "BudgetKernel", "fem_budgeted_substeps"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="fem_budgeted_substeps",
    status="simulator",
    internal=False,
)
