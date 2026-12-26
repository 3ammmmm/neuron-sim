"""Two-snapshot MPM interpolation, PIC/FLIP blending and particle advection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_flip_transfer",
    summary="Two-snapshot MPM grid interpolation, PIC/FLIP blending and particle advection.",
    reference=("Transfer", "mpm_flip_transfer"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
