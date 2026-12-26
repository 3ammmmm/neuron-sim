"""Friction-loss constraint rows for degrees of freedom and tendons."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_friction",
    summary="Friction-loss constraint rows for degrees of freedom and tendons.",
    reference=("run",),
    kernel=("build", "constant_blocks", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
