"""Isotropic solutal expansion and StVK response on a shared MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_solutal_strain",
    summary="Concentration-driven free swelling with per-material coefficients and StVK elastic response on an MPM grid.",
    reference=("SolutalStrainResult", "mpm_solutal_strain"),
    kernel=("build", "BINDING", "ParticleData", "SolutalStrainResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
