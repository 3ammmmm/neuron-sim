"""Sparse solve of the mass-matrix system from its tree-structured factors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="solve_m",
    summary="Sparse tree substitutions that solve the factored mass-matrix system.",
    reference=("solve", "run"),
    kernel=("build", "emit_solve", "emit", "sbuf_bytes"),
    static=("BINDING", "solve_levels", "solve_lanes", "factor_lanes", "factor_components"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
