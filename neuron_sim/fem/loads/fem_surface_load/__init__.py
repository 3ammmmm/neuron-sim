"""Current-area loads on declared triangular faces of a tetrahedral mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_surface_load",
    summary="Pressure and traction loads on current boundary triangles of a tetrahedral mesh.",
    reference=("FemSurfaceLoad", "fem_surface_load"),
    kernel=("build", "FemSurfaceLoad", "BINDING", "emit", "SurfaceKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
