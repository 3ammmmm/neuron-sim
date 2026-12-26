"""Shared isothermal pressure and compliant volume projection on connected closed chambers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_connected_chambers",
    summary="Fused prediction, ordered compliant chamber sweeps and final pressure diagnostics.",
    reference=("ConnectedChambersStep", "pbd_connected_chambers"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
