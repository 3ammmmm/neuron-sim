"""Signed-distance contact candidates between planes and ellipsoids."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_plane_ellipsoid",
    summary="One signed-distance contact candidate per plane and ellipsoid pair, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "prepare_constants", "execute_ops", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
