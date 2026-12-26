"""Six constraint rows for each weld equality."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_equality_weld",
    summary="Six constraint rows for each weld equality.",
    reference=("run",),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "OUTPUTS", "BINDING", "groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
