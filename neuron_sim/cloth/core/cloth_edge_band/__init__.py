"""Boundary loops and axial trim loads on a triangulated cloth."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_edge_band",
    summary="Boundary loops and axial spring, damper and preload forces on cloth boundary edges.",
    reference=("ClothEdgeBand", "boundary_loops", "cloth_edge_band"),
    kernel=("build", "ClothEdgeBand", "BINDING", "boundary_loops", "emit", "BandKernel", "cloth_edge_band"),
    static=(),
    host=(),
    device_entry="cloth_edge_band",
    status="simulator",
    internal=False,
)
