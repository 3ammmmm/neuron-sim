"""Joint and tendon springs and dampers, and the aggregation of all passive forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="passive",
    summary="Joint, tendon and body passive loads in generalized coordinates.",
    reference=("cable_tension", "cable", "run"),
    kernel=("build", "emit", "coefficients", "sbuf_bytes"),
    static=("BINDING", "cable_mask", "check_springlength", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
