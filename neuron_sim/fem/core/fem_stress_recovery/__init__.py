"""Current-volume recovery of spatial stress on tetrahedral material patches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_stress_recovery",
    summary="Recover Cauchy stress per element, node patch and surface point, with surface tractions.",
    reference=("FemStressRecovery", "fem_stress_recovery"),
    kernel=("build", "FemStressRecovery", "BINDING", "emit", "RecoveryKernel", "fem_stress_recovery"),
    static=(),
    host=(),
    device_entry="fem_stress_recovery",
    status="simulator",
    internal=False,
)
