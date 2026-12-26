"""Independent scalar random-walk filters that fuse several noisy sources per channel."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scalar_observation_fusion",
    summary="One frame of independent scalar random-walk filters fusing several noisy sources per channel.",
    reference=("FusionState", "FusionResult", "scalar_observation_fusion"),
    kernel=("build", "BINDING", "FusionState", "FusionResult", "emit", "scalar_observation_fusion"),
    static=(),
    host=(),
    device_entry="scalar_observation_fusion",
    status="simulator",
    internal=False,
)
