"""World-space shadow queries from surface points to one light per sample."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shadow_visibility",
    summary="World-space shadow queries from surface points to one light per sample.",
    reference=("ShadowVisibility", "shadow_visibility"),
    kernel=("build", "BINDING", "ShadowVisibility", "emit", "sbuf_bytes", "shadow_visibility"),
    static=(),
    host=(),
    device_entry="shadow_visibility",
    status="chip",
    internal=False,
)
