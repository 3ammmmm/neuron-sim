"""Fused quadratic PIC, moving node contacts and world-frame rigid response."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_rigid_coupling",
    summary="Fused quadratic PIC, moving node contacts and world-frame rigid response.",
    reference=("CoupledStep", "run"),
    kernel=("build", "BINDING", "Grid", "CouplingKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
