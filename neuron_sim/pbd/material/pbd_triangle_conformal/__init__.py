"""Joint compliant projection of the trace-free triangle metric."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_triangle_conformal",
    summary="Jacobi projection of both trace-free metric components of each triangle in one coupled solve.",
    reference=("ConformalStep", "pbd_triangle_conformal"),
    kernel=("build", "ConformalStep", "BINDING", "emit", "pbd_triangle_conformal"),
    static=(),
    host=(),
    device_entry="pbd_triangle_conformal",
    status="simulator",
    internal=False,
)
