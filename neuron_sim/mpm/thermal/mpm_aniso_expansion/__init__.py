"""Directional thermal expansion and StVK forces on a shared MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_aniso_expansion",
    summary="Directional thermal expansion and StVK forces on a shared MPM grid.",
    reference=("AnisoExpansionResult", "mpm_aniso_expansion"),
    kernel=("build", "BINDING", "ParticleData", "AnisoExpansionResult", "emit", "execute_ops", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
