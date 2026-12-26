"""Grouped wrench of supplied world-space loads about per-group reference points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="group_wrench_view",
    summary="Sum supplied body loads into a force and moment per group about each group reference point.",
    reference=("group_wrench_view",),
    kernel=("build", "BINDING", "ViewSpec", "bind", "group_wrench_view", "emit"),
    static=(),
    host=(),
    device_entry="group_wrench_view",
    status="simulator",
    internal=False,
)
