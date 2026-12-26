"""Post-solve no-slip correction with persistent body-local anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_anchor_history",
    summary="Post-solve no-slip correction with persistent body-local contact anchors.",
    reference=("AnchorHistory", "AnchorStep", "noslip_anchor_history"),
    kernel=("build", "BINDING", "AnchorHistory", "AnchorStep", "emit", "noslip_anchor_history"),
    static=(),
    host=(),
    device_entry="noslip_anchor_history",
    status="simulator",
    internal=False,
)
