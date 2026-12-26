"""Contact candidates between a cone and planes, spheres, capsules, height fields and convex hulls."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_cone",
    summary="Contact candidates between a cone and planes, spheres, capsules, height fields and convex hulls.",
    reference=("support", "candidates", "run"),
    kernel=("build", "execute_ops", "emit_support", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
