"""Pairwise-complete lag correlation curves between two observation histories."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_channel_lag",
    summary="Correlate two channel histories over a bounded lag range and pick the best lag.",
    reference=("LagResult", "run"),
    kernel=("build", "BINDING", "LagResult", "LagKernel", "emit", "bind", "evaluate", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
