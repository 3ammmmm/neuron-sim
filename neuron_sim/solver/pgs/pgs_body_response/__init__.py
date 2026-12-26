"""World-space rigid-body contact rows for fixed-budget projected Gauss-Seidel."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_body_response",
    summary="World-space rigid-body contact rows, free row velocity and the row response matrix.",
    reference=("pgs_body_response",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
