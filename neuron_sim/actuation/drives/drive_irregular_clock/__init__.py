"""Event-driven zero-order hold on irregular clocks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_irregular_clock",
    summary="Queued control events on irregular clocks held through first or second order activation.",
    reference=("IrregularClockState", "run"),
    kernel=("build", "BINDING", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
