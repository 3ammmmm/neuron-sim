"""SPH refinement with versioned identities and a buffered pressure stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_topology_transfer",
    summary="Versioned SPH split and merge requests followed by a buffered pressure stencil.",
    reference=("TopologyCache", "sph_topology_transfer"),
    kernel=("build", "NeighborCache", "TopologyCache", "BINDING", "emit", "sph_topology_transfer"),
    static=(),
    host=(),
    device_entry="sph_topology_transfer",
    status="simulator",
    internal=False,
)
