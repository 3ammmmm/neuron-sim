"""Grouped support loads and their plane projection from measured point wrenches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_support_wrench",
    summary="Group measured point wrenches and project their totals onto a support plane.",
    reference=("SupportWrench", "view_support_wrench"),
    kernel=("build", "SupportWrench", "BINDING", "emit", "view_support_wrench"),
    static=(),
    host=(),
    device_entry="view_support_wrench",
    status="simulator",
    internal=False,
)
