"""Single-sweep cable handoff, with runtime ownership and ordered support loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_reel_handoff",
    summary="Single-sweep cable handoff, with runtime ownership and ordered support loads.",
    reference=("CableReelHandoff", "run"),
    kernel=("build", "CableReelHandoff", "emit", "run"),
    static=("STAGES", "STATE", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
