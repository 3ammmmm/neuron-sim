"""Explicit reference-tetrahedron heat diffusion stability budget."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_heat_step_budget",
    summary="Explicit reference-tetrahedron heat diffusion stability budget.",
    reference=("FemHeatStepBudget", "fem_heat_step_budget"),
    kernel=("build", "FemHeatStepBudget", "BINDING", "RADIX", "emit", "HeatKernel", "fem_heat_step_budget"),
    static=(),
    host=(),
    device_entry="fem_heat_step_budget",
    status="simulator",
    internal=False,
)
