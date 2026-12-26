"""One masked normal constraint per frictionless contact slot."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_contact_frictionless",
    summary="One masked normal constraint per frictionless contact slot.",
    reference=("run",),
    kernel=("build", "coefficients", "emit", "empty_kernel", "contact_kernel", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
