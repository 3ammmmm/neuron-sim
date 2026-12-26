"""Contact candidates between planes and spheres."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_plane_sphere",
    summary="One signed-distance contact candidate per plane and sphere pair, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "execute_ops", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
