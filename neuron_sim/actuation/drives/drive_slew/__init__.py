"""Batched asymmetric control slew limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_slew",
    summary="Runtime asymmetric slew limits for independent control channels.",
    reference=("SlewResult", "run"),
    kernel=("build", "BINDING", "SlewResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
