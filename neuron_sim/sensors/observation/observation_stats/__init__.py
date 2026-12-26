"""Running per-channel observation statistics shared across environments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_stats",
    summary="Merge an observation frame into running per-channel count, mean and variance and normalize it.",
    reference=("StatsResult", "observation_stats"),
    kernel=("build", "StatsResult", "Frame", "BINDING", "emit", "observation_stats"),
    static=(),
    host=(),
    device_entry="observation_stats",
    status="simulator",
    internal=False,
)
