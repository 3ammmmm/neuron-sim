"""Constraint solve on assembled contact rows restored to fixed order, with forces scattered back."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cone_step",
    summary="Restore fixed solver row order from assembled contact rows, solve, and scatter forces back.",
    reference=("cone_step", "run"),
    kernel=("build", "emit", "build_resident"),
    static=("STAGES", "BINDING", "ConeGroups", "ConeStep", "group_layout"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
