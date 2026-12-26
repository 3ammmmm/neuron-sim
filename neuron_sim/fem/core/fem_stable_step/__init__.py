"""Tetrahedral wave-speed step limits and bounded explicit substeps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_stable_step",
    summary="Plan equal explicit substeps per environment from the tetrahedral elastic wave transit time.",
    reference=("FemStableStep", "fem_stable_step"),
    kernel=("build", "FemStableStep", "BINDING", "emit", "StableStepKernel", "fem_stable_step"),
    static=(),
    host=(),
    device_entry="fem_stable_step",
    status="simulator",
    internal=False,
)
