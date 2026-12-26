"""One explicit Stefan-Boltzmann step on deformed tetrahedral boundaries."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_surface_radiation",
    summary="Radiative heat exchange of the deformed exterior of a tetrahedral mesh over one explicit step.",
    reference=("FemSurfaceRadiation", "fem_surface_radiation"),
    kernel=("build", "FemSurfaceRadiation", "BINDING", "emit", "RadiationKernel", "fem_surface_radiation"),
    static=(),
    host=(),
    device_entry="fem_surface_radiation",
    status="simulator",
    internal=False,
)
