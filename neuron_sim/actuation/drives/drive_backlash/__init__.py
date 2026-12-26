"""Two-flank transmission backlash in actuator coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_backlash",
    summary="Two-flank transmission backlash with shared load reduction in actuator coordinates.",
    reference=("BacklashResult", "advance"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="advance",
)
