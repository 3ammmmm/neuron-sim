"""Fixed-count backward Euler for tetrahedral StVK elasticity."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_nonlinear_step",
    summary="Advance a static tetrahedral StVK mesh by one backward Euler step with fixed Newton rounds.",
    reference=("FemNonlinearStep", "fem_nonlinear_step"),
    kernel=("build", "BINDING", "FemNonlinearStep", "emit", "StepKernel", "fem_nonlinear_step"),
    static=(),
    host=(),
    device_entry="fem_nonlinear_step",
    status="simulator",
    internal=False,
)
