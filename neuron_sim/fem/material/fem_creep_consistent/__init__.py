"""Small-strain creep and constrained consistent-mass dynamics."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_creep_consistent",
    summary="Small-strain creep and constrained consistent-mass dynamics.",
    reference=("FemCreepConsistent", "fem_creep_consistent"),
    kernel=("build", "FemCreepConsistent", "emit", "CreepKernel", "fem_creep_consistent"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="fem_creep_consistent",
    status="simulator",
    internal=False,
)
