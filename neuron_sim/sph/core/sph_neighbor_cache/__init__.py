"""Buffered SPH cell lists with independent rebuilds per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_neighbor_cache",
    summary="Buffered SPH neighbor pairs and Poly6 density with independent rebuilds per environment.",
    reference=("NeighborCache", "sph_neighbor_cache"),
    kernel=("build", "BINDING", "NeighborCache", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
