"""Material point interpolation and its transpose on a tetrahedral mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_embedded_surface",
    summary="Bind points to tetrahedra, interpolate nodal states to them and spread point forces to the nodes.",
    reference=("FemEmbeddedSurface", "fem_embedded_surface"),
    kernel=("build", "FemEmbeddedSurface", "BINDING", "emit", "SurfaceKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
