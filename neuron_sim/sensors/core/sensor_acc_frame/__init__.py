"""Acceleration-stage frame sensors: accelerometer, force, torque and frame accelerations."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_acc_frame",
    summary="Acceleration-stage frame sensors: accelerometer, force, torque and frame accelerations.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("SENSOR_TYPES", "BINDING", "plan"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
