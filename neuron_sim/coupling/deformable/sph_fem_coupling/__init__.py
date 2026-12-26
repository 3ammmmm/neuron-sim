"""One fused SPH and tetrahedral volume-node step on a static topology."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fem_coupling",
    summary="Advance SPH particles and tetrahedral volume nodes through moving boundary samples in one step.",
    reference=("sph_fem_coupling",),
    kernel=("build", "BINDING", "MASKS", "emit", "prepare", "unpack", "sph_fem_coupling"),
    static=(),
    host=(),
    device_entry="sph_fem_coupling",
    status="simulator",
    internal=False,
)
