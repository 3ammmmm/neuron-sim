"""Contact candidates between spheres and cylinders."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_sphere_cylinder",
    summary="One contact candidate per sphere and cylinder pair, written to fixed slots without compaction.",
    reference=("run", "candidates"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
