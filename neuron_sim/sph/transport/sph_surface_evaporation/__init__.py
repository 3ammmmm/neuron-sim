"""Mass and heat limited SPH surface evaporation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_surface_evaporation",
    summary="Mass and heat limited evaporation from exposed SPH particles with a conservative state commit.",
    reference=("sph_surface_evaporation",),
    kernel=("build", "BINDING", "emit", "sph_surface_evaporation"),
    static=(),
    host=(),
    device_entry="sph_surface_evaporation",
    status="simulator",
    internal=False,
)
