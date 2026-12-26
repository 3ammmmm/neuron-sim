"""Fixed thermal substeps over a frozen mechanical MPM stencil in one device launch per frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermal_subcycle",
    summary="Fixed thermal substeps with phase change and boundary exchange over a frozen MPM stencil.",
    reference=("ThermalSteps", "ThermalSubcycle", "run"),
    kernel=("build", "ThermalSteps", "ThermalSubcycle", "BINDING", "ThermalData", "Plan", "emit", "frame", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
