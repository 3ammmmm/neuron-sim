"""Consistent surface convection on a tetrahedral mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_surface_convection",
    summary="Consistent convective heat exchange on exterior triangles and the resulting nodal temperatures.",
    reference=("FemSurfaceConvection", "fem_surface_convection"),
    kernel=("build", "BINDING", "FemSurfaceConvection", "emit", "ConvectionKernel", "fem_surface_convection"),
    static=(),
    host=(),
    device_entry="fem_surface_convection",
    status="simulator",
    internal=False,
)
