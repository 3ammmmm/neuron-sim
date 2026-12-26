"""Batched Newton solve of the constraint problem on static constraint rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="solve_newton",
    summary="Batched Newton solve of the constraint problem on static constraint rows.",
    reference=("NewtonContext", "init", "iteration", "run"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
