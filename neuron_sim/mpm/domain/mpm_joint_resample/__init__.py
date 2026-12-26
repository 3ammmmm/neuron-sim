"""Joint MPM merge and split resampling from one snapshot, followed by P2G."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_joint_resample",
    summary="Joint particle merge and split resampling from one resident snapshot, then node-owned P2G.",
    reference=("OK", "EMPTY", "INVALID", "CONFLICT", "INCOMPATIBLE", "FULL", "Result", "mpm_joint_resample",
               "run"),
    kernel=("build", "EXTRA", "Data", "Spec", "emit", "prepare", "unpack", "run"),
    static=("STAGES", "STATE", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
