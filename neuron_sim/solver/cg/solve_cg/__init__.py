"""Preconditioned conjugate-gradient solve of the constraint problem on static constraint rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="solve_cg",
    summary="Preconditioned conjugate-gradient solve of the constraint problem on static constraint rows.",
    reference=("CGContext", "init", "iteration", "run"),
    kernel=("build", "build_resident", "build_loop_resident", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
