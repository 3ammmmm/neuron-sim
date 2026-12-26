"""Fixed-round point contacts with material-aligned sliding friction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_anisotropic",
    summary="Fixed-round projected Gauss-Seidel point contacts with material-aligned sliding friction.",
    reference=("pgs_anisotropic",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
