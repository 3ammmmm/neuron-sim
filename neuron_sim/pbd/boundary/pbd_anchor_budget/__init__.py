"""Compliant point drives with per-drive energy accounts carried between substeps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_anchor_budget",
    summary="Ordered compliant point drives that spend and recover shared per-drive energy accounts.",
    reference=("AnchorBudget", "pbd_anchor_budget"),
    kernel=("build", "AnchorBudget", "Model", "BINDING", "emit", "prepare", "pbd_anchor_budget"),
    static=(),
    host=(),
    device_entry="pbd_anchor_budget",
    status="simulator",
    internal=False,
)
