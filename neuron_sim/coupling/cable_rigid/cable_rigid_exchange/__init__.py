"""Material-addressed cable loads and rigid reactions at frozen geometry."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_rigid_exchange",
    summary="Material-addressed cable loads and rigid reactions at frozen geometry, without integration.",
    reference=("Exchange", "run"),
    kernel=("build", "emit", "run"),
    static=("STAGES", "BINDING", "Exchange", "pack", "unpack"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
