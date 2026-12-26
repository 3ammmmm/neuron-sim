"""Forced convection and one thermal step on a static cable graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_convection",
    summary="Forced convection and one thermal step on a static cable graph.",
    reference=("CableConvection", "run"),
    kernel=("build", "CableConvection", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
