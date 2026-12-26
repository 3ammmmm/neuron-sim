"""Elastic PIC advance on the base MPM step ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_step_entry",
    summary="Fused trilinear PIC step on the MPM step ports, with optional fiber reinforcement.",
    reference=("BINDING", "run"),
    kernel=("build", "BINDING", "UNREAD", "UNCHANGED", "ROLL_NODES", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
