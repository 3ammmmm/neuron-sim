"""Conservative calorimetry on prescribed source-to-target particle edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermal_remesh",
    summary="Conservative mass and enthalpy transfer with temperature recovery along prescribed particle remesh edges.",
    reference=("Result", "run"),
    kernel=("build", "Result", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
