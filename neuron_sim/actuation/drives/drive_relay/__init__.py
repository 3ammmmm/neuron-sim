"""Three-position feedback relays with dwell and first-order activation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_relay",
    summary="Three-position feedback relays with dwell, first-order activation and transmission loads.",
    reference=("RelayResult", "run"),
    kernel=("build", "BINDING", "RelayResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
