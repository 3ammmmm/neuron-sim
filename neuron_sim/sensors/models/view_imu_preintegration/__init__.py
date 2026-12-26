"""Batched IMU preintegration in the initial sensor frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_imu_preintegration",
    summary="Batched left-endpoint IMU preintegration of rotation, velocity and position in the initial sensor frame.",
    reference=("ImuDelta", "view_imu_preintegration"),
    kernel=("build", "ImuDelta", "BINDING", "emit", "view_imu_preintegration"),
    static=(),
    host=(),
    device_entry="view_imu_preintegration",
    status="simulator",
    internal=False,
)
