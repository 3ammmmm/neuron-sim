"""Time-weighted mechanical power limits at step boundaries."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_power_window",
    summary="Time-weighted shared drive power limits over a sliding energy window.",
    reference=("WindowState", "WindowResult", "empty_state", "run"),
    kernel=("build", "WindowState", "PowerResult", "WindowResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
