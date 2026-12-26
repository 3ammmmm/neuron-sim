"""Thermoelastic St. Venant-Kirchhoff response of linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_thermal_strain",
    summary="Isotropic thermal expansion strain, St. Venant-Kirchhoff stress and constrained nodal forces.",
    reference=("FemThermalStrain", "fem_thermal_strain"),
    kernel=("build", "FemThermalStrain", "BINDING", "emit", "ThermalKernel", "fem_thermal_strain"),
    static=(),
    host=(),
    device_entry="fem_thermal_strain",
    status="simulator",
    internal=False,
)
