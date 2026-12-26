"""Matrix-free backward Euler for small-strain tetrahedral elasticity."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_linear_implicit",
    summary="Solve one small-strain tetrahedral backward Euler step with a fixed number of CG rounds.",
    reference=("FemLinearImplicit", "fem_linear_action", "fem_linear_implicit"),
    kernel=("build", "Result", "BINDING", "emit", "ImplicitKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
