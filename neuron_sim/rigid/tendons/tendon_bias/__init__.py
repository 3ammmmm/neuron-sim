"""Tendon-armature bias force added to the generalized bias force."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon_bias",
    summary="Tendon-armature bias force of straight spatial tendon segments.",
    reference=("tendon_dot", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
