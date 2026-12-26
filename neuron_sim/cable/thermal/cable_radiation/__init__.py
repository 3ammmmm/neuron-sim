"""Radiation exchange on a static cable graph with dynamic geometry and zones."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_radiation",
    summary="Radiation exchange on a static cable graph with dynamic geometry and zones.",
    reference=("CableRadiation", "run"),
    kernel=("build", "CableRadiation", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
