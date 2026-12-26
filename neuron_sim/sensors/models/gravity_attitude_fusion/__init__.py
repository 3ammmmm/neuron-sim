"""Gyro prediction with gravity feedback for batched attitude quaternions and gyro biases."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gravity_attitude_fusion",
    summary="Advance attitude quaternions and gyro biases by one gyro prediction and gravity feedback step.",
    reference=("GravityAttitudeResult", "gravity_attitude_fusion"),
    kernel=("build", "BINDING", "GravityAttitudeResult", "emit", "bind", "unpack", "gravity_attitude_fusion"),
    static=(),
    host=(),
    device_entry="gravity_attitude_fusion",
    status="simulator",
    internal=False,
)
