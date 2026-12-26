"""Sequential inelastic momentum exchange between material phases on an MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_phase_exchange",
    summary="Pairwise inelastic momentum exchange with friction between MPM phases and phase-local PIC velocity.",
    reference=("mpm_phase_exchange",),
    kernel=("build", "BINDING", "emit", "execute_ops", "PhaseKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
