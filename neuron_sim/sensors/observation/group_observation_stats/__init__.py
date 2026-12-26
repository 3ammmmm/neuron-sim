"""Running observation statistics kept separately for each environment group."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="group_observation_stats",
    summary="Merge observations into running count, mean and variance per group and normalize them.",
    reference=("run",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
