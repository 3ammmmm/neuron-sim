"""Velocity-stage site and frame sensors: velocimeter, gyro and frame velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_vel_frame",
    summary="Velocity-stage site and frame sensors: velocimeter, gyro, frame linear and angular velocity.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "plan"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
