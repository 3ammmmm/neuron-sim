"""Duration-weighted sleep hysteresis for batched rigid-body islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_hysteresis",
    summary="Advance duration-weighted per-island sleep hysteresis over a ring of recent activity samples.",
    reference=("HysteresisState", "HysteresisResult", "init_state", "run"),
    kernel=("build", "BINDING", "HysteresisState", "HysteresisResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
