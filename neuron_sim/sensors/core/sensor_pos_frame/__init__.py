"""Position-stage magnetometer, camera projection and frame sensors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_pos_frame",
    summary="Position-stage magnetometer, camera projection and frame pose sensors.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("SENSOR_TYPES", "BINDING", "Group", "groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
