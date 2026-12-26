"""Opposing edge rows of each active pyramidal contact."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_contact_pyramidal",
    summary="Opposing edge rows of each active pyramidal contact.",
    reference=("run",),
    kernel=("build", "execute_ops", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
