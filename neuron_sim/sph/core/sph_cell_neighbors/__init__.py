"""Sparse cubic cells for three-dimensional SPH particle pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cell_neighbors",
    summary="Occupied-cell ranks and lexicographic SPH particle pairs from sparse cubic cells.",
    reference=("CellNeighbors", "sph_cell_neighbors"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
