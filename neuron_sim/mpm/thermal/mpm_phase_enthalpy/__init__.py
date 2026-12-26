"""Conservative MPM heat exchange with particle-local phase changes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_phase_enthalpy",
    summary="Conservative MPM heat exchange with particle-local phase changes.",
    reference=("PhaseEnthalpy", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
