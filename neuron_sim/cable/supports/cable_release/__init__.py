"""Sustained cable endpoint release and one nodal commit per frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_release",
    summary="Sustained cable endpoint release and one nodal commit per frame.",
    reference=("CableRelease", "run"),
    kernel=("build", "CableRelease", "BINDING", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
