"""Model-local MPM batch state: exchange, masked reset and velocity promotion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_batch_state",
    summary="Model-local MPM state exchange, masked initialization and velocity promotion.",
    reference=("build", "BatchLayout", "run"),
    kernel=("build", "reset_inputs", "affine_inputs", "emit"),
    static=("STAGES", "Dimensions", "dimensions", "AXES", "FIELDS", "STATE", "READ_ONLY", "SCRATCH", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
