"""Conservative transfer of mass, momentum, heat and species between two SPH clouds."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cloud_remap",
    summary="Conservative Poly6-weighted remap of SPH source particles onto target points.",
    reference=("sph_cloud_remap",),
    kernel=("build", "BINDING", "emit", "run", "sph_cloud_remap"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
