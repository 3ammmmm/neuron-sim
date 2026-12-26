"""Sphere contacts with a closed convex polyhedron."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_sphere_convex",
    summary="Sphere contacts with a closed convex polyhedron, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit_sphere_convex", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables", "feature_tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
