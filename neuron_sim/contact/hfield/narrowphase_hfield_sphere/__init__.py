"""Window-local contacts between a height field and spheres."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_hfield_sphere",
    summary="Window-local prism contacts between a height field and spheres, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "HFieldKernel", "emit_subgrid", "emit_prisms", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
