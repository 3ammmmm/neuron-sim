"""Directed capstan wraps with resident material history, time-major within each environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_capstan",
    summary="Directed capstan wraps with resident material history, time-major within each environment.",
    reference=("CableCapstan", "run"),
    kernel=("build", "CableCapstan", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
