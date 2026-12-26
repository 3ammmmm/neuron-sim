"""Lower and upper tendon-limit constraint rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_limit_tendon",
    summary="Lower and upper tendon-limit constraint rows.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "row_table"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
