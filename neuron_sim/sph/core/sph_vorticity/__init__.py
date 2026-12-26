"""SPH vorticity confinement over a supplied undirected neighbor graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_vorticity",
    summary="SPH vorticity confinement acceleration and velocity kick over supplied undirected pairs.",
    reference=("sph_vorticity",),
    kernel=("build", "BINDING", "emit", "sph_vorticity"),
    static=(),
    host=(),
    device_entry="sph_vorticity",
    status="simulator",
    internal=False,
)
