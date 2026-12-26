"""Backward Euler with consistent Rayleigh damping on small tetrahedral meshes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_consistent_damping",
    summary="Backward Euler with consistent Rayleigh damping on small tetrahedral meshes.",
    reference=("FemConsistentDamping", "run"),
    kernel=("build", "FemConsistentDamping", "emit", "DampingKernel", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
