"""Body-level gravity compensation on all generalized coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="passive_gravcomp",
    summary="Body-level gravity compensation projected into generalized coordinates.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "body_ids"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
