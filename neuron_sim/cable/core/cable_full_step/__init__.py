"""One coupled axial and bending step for directed cable chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_full_step",
    summary="One coupled axial, damping and bending step on directed cable chains.",
    reference=("CableFullStep", "run"),
    kernel=("build", "CableFullStep", "BINDING", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
