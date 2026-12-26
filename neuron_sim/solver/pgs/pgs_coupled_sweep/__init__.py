"""Fixed-budget projected Gauss-Seidel for box-constrained row blocks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_coupled_sweep",
    summary="Static-order box-constrained projected Gauss-Seidel on independent row blocks.",
    reference=("INACTIVE", "ZERO_RESPONSE", "FREE", "LOWER", "UPPER", "FIXED", "pgs_coupled_sweep"),
    kernel=("build", "BINDING", "INACTIVE", "ZERO_RESPONSE", "FREE", "LOWER", "UPPER", "FIXED", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
