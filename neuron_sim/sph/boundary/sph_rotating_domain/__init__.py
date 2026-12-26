"""SPH pressure and finite transport in a moving, rotating frame per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_rotating_domain",
    summary="Advance SPH particles under pressure and fictitious forces in a moving rotating frame.",
    reference=("sph_rotating_domain",),
    kernel=("build", "BINDING", "emit", "pack", "sph_rotating_domain"),
    static=(),
    host=(),
    device_entry="sph_rotating_domain",
    status="simulator",
    internal=False,
)
