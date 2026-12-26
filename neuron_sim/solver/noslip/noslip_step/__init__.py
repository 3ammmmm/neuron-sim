"""Monolithic NoSlip post-pass on solved row forces, before integration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_step",
    summary="NoSlip friction sweeps on solved constraint row forces, before integration.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("STAGES", "BINDING", "friction_blocks"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
