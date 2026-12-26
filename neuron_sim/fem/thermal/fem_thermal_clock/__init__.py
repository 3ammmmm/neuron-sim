"""Independent mechanical and convection clocks on a shared tetrahedral mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_thermal_clock",
    summary="Merged mechanical substeps and thermal convection deadlines on a shared tetrahedral mesh.",
    reference=("FemThermalClock", "fem_thermal_clock"),
    kernel=("build", "FemThermalClock", "emit", "ClockKernel", "fem_thermal_clock"),
    static=("STAGES", "STATE", "BINDING"),
    host=(),
    device_entry="fem_thermal_clock",
    status="simulator",
    internal=False,
)
