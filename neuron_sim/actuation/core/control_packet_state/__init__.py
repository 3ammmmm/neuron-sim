"""Batched control packet reception and timeout fallback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="control_packet_state",
    summary="Batched control packet reception with sequence history and timeout fallback.",
    reference=("ControlPacketResult", "control_packet_state"),
    kernel=("build", "BINDING", "ControlPacketResult", "bind", "result", "emit", "control_packet_state"),
    static=(),
    host=(),
    device_entry="control_packet_state",
    status="simulator",
    internal=False,
)
