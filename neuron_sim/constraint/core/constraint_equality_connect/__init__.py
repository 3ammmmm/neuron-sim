"""Three translational constraint rows for each connect equality."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_equality_connect",
    summary="Three translational constraint rows for each connect equality.",
    reference=("run",),
    kernel=("build", "emit", "family_kernel", "sbuf_bytes"),
    static=("STAGES", "BINDING", "connect_table"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
