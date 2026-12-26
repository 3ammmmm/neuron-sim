"""Current-area heat flux and prescribed nodal temperatures on a tetrahedral mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_thermal_boundary",
    summary="Surface heat flux on current exterior areas and prescribed nodal temperatures over one step.",
    reference=("FemThermalBoundary", "fem_thermal_boundary"),
    kernel=("build", "FemThermalBoundary", "BINDING", "emit", "ThermalKernel", "fem_thermal_boundary"),
    static=(),
    host=(),
    device_entry="fem_thermal_boundary",
    status="simulator",
    internal=False,
)
