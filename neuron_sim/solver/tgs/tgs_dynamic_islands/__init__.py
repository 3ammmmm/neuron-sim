"""Batched normal TGS substeps with substep-local dynamic islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_dynamic_islands",
    summary="Normal TGS substeps that sweep contact rows grouped by dynamic island.",
    reference=("DynamicIslandTrace", "tgs_dynamic_islands"),
    kernel=("build", "BINDING", "DynamicIslandTrace", "emit", "tgs_dynamic_islands"),
    static=(),
    host=(),
    device_entry="tgs_dynamic_islands",
    status="simulator",
    internal=False,
)
