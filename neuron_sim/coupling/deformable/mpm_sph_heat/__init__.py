"""Explicit heat exchange between MPM and SPH particles within a smoothing radius."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_sph_heat",
    summary="Synchronous explicit heat exchange between MPM and SPH particle sets.",
    reference=("ParticleHeat", "mpm_sph_heat"),
    kernel=("build", "ParticleHeat", "Plan", "emit", "frame", "mpm_sph_heat", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="mpm_sph_heat",
    status="simulator",
    internal=False,
)
