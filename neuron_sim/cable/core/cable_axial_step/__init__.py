"""One axial spring-damper step on a cable graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_axial_step",
    summary="One axial spring-damper and semi-implicit step on a cable graph.",
    reference=("CableAxialStep", "run"),
    kernel=("build", "CableAxialStep", "BINDING", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
