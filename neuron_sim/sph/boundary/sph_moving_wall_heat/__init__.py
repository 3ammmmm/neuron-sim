"""Conservative heat exchange between SPH particles and moving wall samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_moving_wall_heat",
    summary="Exchange heat between SPH particles and moving wall samples with synchronous relaxed sweeps.",
    reference=("sph_moving_wall_heat",),
    kernel=("build", "emit", "sph_moving_wall_heat"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="sph_moving_wall_heat",
    status="simulator",
    internal=False,
)
