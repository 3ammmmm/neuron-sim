"""DC motor winding response with asymmetric current slew limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_current_slew",
    summary="DC motor winding response with asymmetric slew limits on the current.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "batches"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
