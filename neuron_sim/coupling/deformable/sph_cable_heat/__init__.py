"""Conservative heat exchange between SPH particles and sampled cable segments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cable_heat",
    summary="Exchange heat between SPH particles and cable segment samples and advance both temperatures once.",
    reference=("CableHeat", "sph_cable_heat"),
    kernel=("build", "CableHeat", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
