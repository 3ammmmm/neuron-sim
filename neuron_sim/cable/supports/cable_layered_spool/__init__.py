"""Finite layered cable drums with resident angle and velocity state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_layered_spool",
    summary="Finite layered cable drums with resident angle and velocity state.",
    reference=("CableLayeredSpool", "run"),
    kernel=("build", "CableLayeredSpool", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
