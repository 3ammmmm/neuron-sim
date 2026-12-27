"""Signed two-slot capsule contacts with boxes and convex meshes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_capsule_convex",
    summary="Signed two-slot capsule contacts with boxes and convex meshes, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit_capsule_convex", "emit", "sbuf_bytes"),
    static=("STAGES", "EDGE_TOL", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
