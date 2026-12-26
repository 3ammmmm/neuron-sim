"""DC supply buses with resistive losses and shared regenerative loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_dc_bus",
    summary="One DC bus step per supply group with resistive losses, storage limits and runtime motor membership.",
    reference=("BusResult", "run"),
    kernel=("build", "BINDING", "BusSpec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
