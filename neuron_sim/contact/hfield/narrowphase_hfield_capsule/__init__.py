"""Window-local contacts between a height field and capsules."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_hfield_capsule",
    summary="Window-local prism contacts between a height field and capsules, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="segment",
)
