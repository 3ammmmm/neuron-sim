"""Explicit SPH density diffusion over undirected neighbor slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_density_diffusion",
    summary="One explicit SPH density diffusion step with pair exchange, density rate and new density.",
    reference=("sph_density_diffusion",),
    kernel=("build", "BINDING", "emit", "sph_density_diffusion"),
    static=(),
    host=(),
    device_entry="sph_density_diffusion",
    status="simulator",
    internal=False,
)
