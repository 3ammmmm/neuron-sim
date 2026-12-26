"""Post-solve body accelerations, external wrenches and internal forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rne_postconstraint",
    summary="Body accelerations and COM-frame external and internal wrenches after the constraint solve.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
