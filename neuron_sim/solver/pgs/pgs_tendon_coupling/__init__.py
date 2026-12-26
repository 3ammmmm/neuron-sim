"""Fixed-budget velocity PGS for polynomial tendon equalities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_tendon_coupling",
    summary="Fixed-budget velocity projected Gauss-Seidel for polynomial tendon equalities.",
    reference=("solve",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
