"""Complete-case channel covariance accumulated per environment and group."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_channel_covariance",
    summary="Accumulate counts, means and centered products of observation channels with resets.",
    reference=("ChannelMoments", "run"),
    kernel=("build", "BINDING", "ChannelMoments", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
