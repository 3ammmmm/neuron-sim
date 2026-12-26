"""Fixed-layout equality constraint rows coupling one or two tendon lengths."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_equality_tendon",
    summary="Fixed-layout equality constraint rows coupling one or two tendon lengths.",
    reference=("run",),
    kernel=("build", "execute_ops", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
