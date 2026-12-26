"""Fixed-budget velocity PGS for coupled tendon lengths and unilateral stops."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_tendon_rows",
    summary="Fixed-budget velocity projected Gauss-Seidel for coupled tendon lengths and unilateral stops.",
    reference=("solve",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
