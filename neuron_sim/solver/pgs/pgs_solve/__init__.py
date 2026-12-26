"""Fixed-round projected Gauss-Seidel solve with mixed-row and rigid-contact histories."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_solve",
    summary="Fixed-round projected Gauss-Seidel solve with mixed-row and rigid-contact histories.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("STATE", "HISTORY", "BINDING", "EXTENSION"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
