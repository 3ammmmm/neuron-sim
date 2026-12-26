"""Contact assembly for decomposed meshes, with contacts reported on the source geometries."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="nonconvex_contacts",
    summary="Contact assembly for decomposed meshes, with contacts reported on the source geometries.",
    reference=("compact", "run"),
    kernel=("build", "NonconvexPlan", "emit", "execute_ops", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
