"""Matrix-free directional derivative of tetrahedral StVK internal forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_tangent_action",
    summary="Matrix-free directional derivative of tetrahedral StVK internal forces.",
    reference=("FemTangentAction", "fem_tangent_action"),
    kernel=("build", "FemTangentAction", "BINDING", "emit", "TangentKernel", "fem_tangent_action"),
    static=(),
    host=(),
    device_entry="fem_tangent_action",
    status="simulator",
    internal=False,
)
