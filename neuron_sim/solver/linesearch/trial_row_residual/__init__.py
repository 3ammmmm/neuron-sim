"""Evaluate a line-search candidate in constraint row space."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="trial_row_residual",
    summary="Constraint row residuals at one line-search step per environment.",
    reference=("trial_row_residual",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
