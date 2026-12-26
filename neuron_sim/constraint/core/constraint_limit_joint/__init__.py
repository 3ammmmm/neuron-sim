"""Joint-limit constraint rows for hinge, slide and ball joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_limit_joint",
    summary="Joint-limit constraint rows for hinge, slide and ball joints.",
    reference=("run",),
    kernel=("build", "execute_ops", "emit", "coefficients", "sbuf_bytes"),
    static=("STAGES", "BINDING", "LimitSlots", "slots"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
