"""Conservative heat exchange between SPH particles and a tetrahedral surface."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fem_heat_exchange",
    summary="Exchange heat between SPH particles and tetrahedral surface samples with capped power.",
    reference=("sph_fem_heat_exchange",),
    kernel=("build", "BINDING", "emit", "prepare"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)
