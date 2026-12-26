"""DC motor windings with enabled drive, an isolated open circuit or a shorting brake."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="motor_power_off",
    summary="Advance DC motor winding current with open or shorted terminals and account the energy.",
    reference=("OPEN", "SHORT", "MotorPowerOffResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
