"""Fixed-capacity observation rings read back at requested ages."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_history",
    summary="Append observation frames to per-environment rings and gather the frames at requested ages.",
    reference=("HistoryResult", "observation_history"),
    kernel=("build", "BINDING", "HistorySpec", "HistoryResult", "bind", "emit", "unpack", "observation_history"),
    static=(),
    host=(),
    device_entry="observation_history",
    status="simulator",
    internal=False,
)
