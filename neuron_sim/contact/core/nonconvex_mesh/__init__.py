"""Convex decomposition of nonconvex collision meshes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="nonconvex_mesh",
    summary="Decompose closed triangle meshes into convex pieces and load the expanded collision model.",
    reference=(),
    kernel=(),
    static=("BINDING", "SEAM", "SEAM_LIMIT", "decompose", "seam_counts", "contact_table"),
    host=("load",),
    device_entry=None,
    status="chip",
    internal=False,
)
