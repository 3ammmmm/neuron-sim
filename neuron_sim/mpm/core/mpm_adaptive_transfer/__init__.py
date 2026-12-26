"""Adaptive PIC/FLIP transfer over an environment-local, dynamic stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_adaptive_transfer",
    summary="Adaptive PIC/FLIP grid-to-particle transfer over an environment-local, dynamic stencil.",
    reference=("Transfer", "mpm_adaptive_transfer"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
