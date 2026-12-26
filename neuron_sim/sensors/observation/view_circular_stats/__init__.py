"""Weighted circular statistics of grouped periodic channels with unwrapped history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_circular_stats",
    summary="Reduce grouped periodic samples to circular means, concentrations and unwrapped history.",
    reference=("CircularStats", "run"),
    kernel=("build", "CircularStats", "BINDING", "emit", "bind", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
