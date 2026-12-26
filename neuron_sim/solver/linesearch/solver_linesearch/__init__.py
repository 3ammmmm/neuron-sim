"""Batched primal line search shared by CG and Newton."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="solver_linesearch",
    summary="Batched primal line search along the solver direction, shared by CG and Newton.",
    reference=("LSPoint", "linesearch_result", "linesearch"),
    kernel=("build", "BINDING", "execute_ops", "emit_linesearch"),
    static=("TANGENT_I", "TANGENT_J"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
