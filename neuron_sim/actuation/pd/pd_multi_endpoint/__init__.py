"""Weighted implicit PD for simultaneous world-frame endpoint tasks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_multi_endpoint",
    summary="Joint implicit endpoint drives on resident environment tiles.",
    reference=("MultiEndpointResult", "step"),
    kernel=("build", "BINDING", "MultiEndpointResult", "Spec", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
