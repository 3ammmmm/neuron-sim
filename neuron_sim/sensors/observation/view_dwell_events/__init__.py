"""One-shot dwell events on batched observations with hysteresis and per-row lifetimes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_dwell_events",
    summary="Fire one pulse per stay once an observation has held above its threshold long enough.",
    reference=("DwellState", "DwellResult", "view_dwell_events"),
    kernel=("build", "BINDING", "DwellState", "DwellResult", "emit", "DwellKernel", "view_dwell_events"),
    static=(),
    host=(),
    device_entry="view_dwell_events",
    status="simulator",
    internal=False,
)
