"""Minimum-image Poly6 pressure step with particle-local support in a periodic box."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_periodic_multires",
    summary="Advance SPH particles in a periodic box with minimum-image pairs and per-particle Poly6 support.",
    reference=("sph_periodic_multires",),
    kernel=("build", "emit", "pack", "unpack", "sph_periodic_multires"),
    static=("STAGES", "BINDING", "float32_inputs"),
    host=(),
    device_entry="sph_periodic_multires",
    status="simulator",
    internal=False,
)
