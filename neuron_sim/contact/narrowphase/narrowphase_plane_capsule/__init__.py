"""Contact candidates between planes and capsules."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_plane_capsule",
    summary="Two signed-distance contact candidates per plane and capsule pair, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "prepare_constants", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
