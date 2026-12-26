"""Progressive unilateral end cushions in actuator length space."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_end_cushion",
    summary="Instantaneous spring and damping forces of unilateral end cushions in actuator length space.",
    reference=("CushionResult", "run"),
    kernel=("build", "CushionResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
