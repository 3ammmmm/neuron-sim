"""Contact candidates between pairs of spheres."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_sphere_sphere",
    summary="One contact candidate per pair of spheres, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "execute_ops", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
