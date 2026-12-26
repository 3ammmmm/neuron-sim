"""Acceleration-stage actuator, joint actuator and tendon actuator force sensors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_acc_scalar",
    summary="Acceleration-stage actuator, joint actuator and tendon actuator force sensors.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "indices"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
