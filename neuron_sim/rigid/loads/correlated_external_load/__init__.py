"""Time-correlated scalar disturbances along world or body-fixed directions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="correlated_external_load",
    summary="Time-correlated scalar disturbances applied as body wrenches along world or body-fixed directions.",
    reference=("LoadHistory", "correlated_external_load"),
    kernel=("build", "LoadHistory", "BINDING", "Frame", "emit", "bind", "correlated_external_load"),
    static=(),
    host=(),
    device_entry="correlated_external_load",
    status="simulator",
    internal=False,
)
