"""Variable-duration TGS contact sweeps with interval-valued impulse history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_history_timestep",
    summary="Variable-duration TGS contact sweeps that carry interval-valued impulse history.",
    reference=("HistoryTrace", "tgs_history_timestep"),
    kernel=("build", "FrameHistory", "HistoryTrace", "BINDING", "emit", "tgs_history_timestep"),
    static=(),
    host=(),
    device_entry="tgs_history_timestep",
    status="simulator",
    internal=False,
)
