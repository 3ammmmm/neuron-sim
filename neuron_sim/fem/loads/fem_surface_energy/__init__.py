"""Constant surface tension on selected tetrahedral boundary triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_surface_energy",
    summary="Surface tension energy, area gradients and nodal forces on tetrahedral boundary triangles.",
    reference=("FemSurfaceEnergy", "fem_surface_energy"),
    kernel=("build", "BINDING", "FemSurfaceEnergy", "emit", "SurfaceKernel", "fem_surface_energy"),
    static=(),
    host=(),
    device_entry="fem_surface_energy",
    status="simulator",
    internal=False,
)
