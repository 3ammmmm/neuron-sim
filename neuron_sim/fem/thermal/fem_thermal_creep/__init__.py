"""Temperature-banded small-strain creep with explicit heat recovery."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_thermal_creep",
    summary="Temperature-banded tetrahedral creep, its recovered heat and surface convection in one step.",
    reference=("FemThermalCreep", "fem_thermal_creep"),
    kernel=("build", "FemThermalCreep", "emit", "ThermalCreepKernel", "fem_thermal_creep"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="fem_thermal_creep",
    status="simulator",
    internal=False,
)
