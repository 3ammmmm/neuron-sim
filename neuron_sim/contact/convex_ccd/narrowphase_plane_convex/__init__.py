"""Plane contacts for boxes and convex mesh assets."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_plane_convex",
    summary="Plane contacts for boxes and convex mesh assets, four slots per pair, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "BOX_CORNER_ORDER", "tables"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
