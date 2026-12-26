"""Tetrahedral boundary faces, surface nodes and current face geometry."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_boundary_mesh",
    summary="Extract the reference-wound boundary faces of a tetrahedral mesh and their current area and normal.",
    reference=("FemBoundaryMesh", "fem_boundary_mesh"),
    kernel=("build", "FemBoundaryMesh", "BINDING", "emit", "BoundaryKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
