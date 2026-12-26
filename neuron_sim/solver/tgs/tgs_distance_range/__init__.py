"""Fixed-count TGS distance limits for independent pairs of rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_distance_range",
    summary="Fixed-count TGS distance range limits for independent rigid-body pairs.",
    reference=("DistanceRangeTrace", "tgs_distance_range"),
    kernel=("build", "BINDING", "DistanceRangeTrace", "emit", "tgs_distance_range"),
    static=(),
    host=(),
    device_entry="tgs_distance_range",
    status="simulator",
    internal=False,
)
