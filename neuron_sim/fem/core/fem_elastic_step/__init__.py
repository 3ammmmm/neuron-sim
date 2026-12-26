"""One batched tetrahedral StVK step with material damping and body loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_elastic_step",
    summary="Advance tetrahedral StVK nodes by one step with material damping, body loads and fixed-node reactions.",
    reference=("FemElasticStep", "fem_elastic_step"),
    kernel=("build", "FemMassLoad", "FemElasticStep", "BINDING", "emit", "ElasticKernel", "fem_elastic_step"),
    static=(),
    host=(),
    device_entry="fem_elastic_step",
    status="chip",
    internal=False,
)
