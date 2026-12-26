"""Lumped actuator thermal state with temperature-derated torque limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_thermal",
    summary="One lumped thermal step per actuator with temperature-derated torque limits and heat losses.",
    reference=("ThermalResult", "run"),
    kernel=("build", "BINDING", "ThermalSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
