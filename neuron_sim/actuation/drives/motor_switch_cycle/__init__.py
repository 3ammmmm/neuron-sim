"""Edge-aligned PWM switching of DC motor windings at constant shaft speed."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="motor_switch_cycle",
    summary="Integrate DC winding current through edge-aligned PWM intervals over one step.",
    reference=("MAX_INTERVALS", "MotorSwitchCycleResult", "run"),
    kernel=("build", "MAX_INTERVALS", "BINDING", "MotorSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
