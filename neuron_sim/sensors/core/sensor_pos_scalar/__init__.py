"""Position-stage scalar, joint and subtree center-of-mass sensors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_pos_scalar",
    summary="Position-stage joint, tendon, actuator, ball quaternion, clock and subtree center-of-mass sensors.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "indices"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
