"""Conservative SPH heat exchange with a moving triangle mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cloth_heat",
    summary="Exchange heat between SPH particles and material points on a moving triangle mesh for one frame.",
    reference=("sph_cloth_heat",),
    kernel=("build", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
