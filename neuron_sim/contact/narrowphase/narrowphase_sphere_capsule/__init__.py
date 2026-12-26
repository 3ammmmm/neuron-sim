"""Contact candidates between spheres and capsules."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_sphere_capsule",
    summary="One contact candidate per sphere and capsule pair, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
