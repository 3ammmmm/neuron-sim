"""Scalar actuator dynamics, forces and their projection onto the joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuation",
    summary="Scalar actuator dynamics, actuator forces and their projection onto the joints.",
    reference=("run", "transmit"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
