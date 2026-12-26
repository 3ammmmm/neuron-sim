"""Explicit, capacity-limited heat exchange across moving SPH boundaries."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_rigid_heat",
    summary="Capacity-limited two-sided heat exchange between SPH particles and moving rigid boundary samples.",
    reference=("sph_rigid_heat",),
    kernel=("build", "BINDING", "emit", "prepare", "run", "sph_rigid_heat"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
