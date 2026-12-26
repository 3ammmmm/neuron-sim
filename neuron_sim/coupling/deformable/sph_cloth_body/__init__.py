"""One simultaneous SPH, triangle cloth and rigid attachment exchange."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cloth_body",
    summary="Advance SPH particles, triangle cloth nodes and attached rigid bodies from one common snapshot.",
    reference=("sph_cloth_body",),
    kernel=("build", "BINDING", "Topology", "emit", "batches", "unpack", "sph_cloth_body"),
    static=(),
    host=(),
    device_entry="sph_cloth_body",
    status="simulator",
    internal=False,
)
