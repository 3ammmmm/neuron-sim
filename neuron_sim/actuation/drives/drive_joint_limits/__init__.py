"""Project actuator force requests onto slew and shared power limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_joint_limits",
    summary="Projects actuator force requests onto slew limits and shared drive and regeneration power budgets.",
    reference=("JointLimitResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
