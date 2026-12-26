"""Velocity-stage scalar, ball-joint and precomputed subtree sensors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_vel_scalar",
    summary="Velocity-stage scalar sensors: joint, tendon, actuator and ball velocities, subtree momentum.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "gather"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
