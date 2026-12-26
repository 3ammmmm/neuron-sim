"""Capsule–cylinder contact candidates as a standalone compacting segment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_capsule_cylinder",
    summary="Capsule-cylinder contact candidates through the shared candidate emitter, compacted into contacts when run alone.",
    reference=("run",),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
