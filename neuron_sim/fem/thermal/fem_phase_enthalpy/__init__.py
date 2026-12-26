"""Lumped enthalpy balance for linear reference tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_phase_enthalpy",
    summary="Lumped enthalpy balance for linear reference tetrahedra.",
    reference=("FemPhaseEnthalpy", "fem_phase_enthalpy"),
    kernel=("build", "BINDING", "FemPhaseEnthalpy", "emit", "PhaseKernel", "fem_phase_enthalpy"),
    static=(),
    host=(),
    device_entry="fem_phase_enthalpy",
    status="simulator",
    internal=False,
)
