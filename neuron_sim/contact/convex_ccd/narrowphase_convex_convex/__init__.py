"""Four face or edge contact candidates per box/mesh or mesh/mesh convex pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_convex_convex",
    summary="Four face or edge contact candidates per box/mesh or mesh/mesh convex pair.",
    reference=("candidates_with_validity", "candidates", "run"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "Features", "tables"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
