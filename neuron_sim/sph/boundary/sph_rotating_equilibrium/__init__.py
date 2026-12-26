"""Well-balanced SPH step in a uniformly rotating frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_rotating_equilibrium",
    summary="Advance SPH particles in a uniformly rotating frame with a well-balanced hydrostatic background.",
    reference=("sph_rotating_equilibrium",),
    kernel=("build", "emit", "prepare", "unpack", "sph_rotating_equilibrium"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="sph_rotating_equilibrium",
    status="simulator",
    internal=False,
)
