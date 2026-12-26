"""Instantaneous readings at rigidly mounted IMUs for runtime body and mount assignments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="imu_specific_force",
    summary="Compute point acceleration, specific force, gyro rate and angular acceleration at mounted IMUs.",
    reference=("imu_specific_force",),
    kernel=("build", "BINDING", "ImuData", "prepare", "emit", "imu_specific_force"),
    static=(),
    host=(),
    device_entry="imu_specific_force",
    status="simulator",
    internal=False,
)
