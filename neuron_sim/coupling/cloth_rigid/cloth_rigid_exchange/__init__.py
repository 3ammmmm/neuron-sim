"""Instantaneous loads between current cloth material points and body anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_rigid_exchange",
    summary="Instantaneous loads between current cloth material points and body anchors, without integration.",
    reference=("Exchange", "run"),
    kernel=("build", "Exchange", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
