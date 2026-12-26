"""Height-field/convex contacts: whole small fields in prism order, larger fields through a moving window."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_hfield_convex",
    summary="Height-field/convex prism contacts, whole small fields or a moving window, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "CONE", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
