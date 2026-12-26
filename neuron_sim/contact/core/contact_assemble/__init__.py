"""Static contact assembly: broadphase, the narrowphase families, then one compaction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_assemble",
    summary="Dispatch the collision families of a model and compact all candidates into contacts.",
    reference=("run",),
    kernel=("build", "emit", "execute_ops", "ContactKernel", "Assembly", "build_resident", "sbuf_bytes"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
