"""Resident fixed-order motor and unilateral stop sweeps on shared axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_motor_limit",
    summary="Fixed-round motor and stop impulses on shared scalar axes.",
    reference=("MotorLimitResult", "pgs_motor_limit"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
