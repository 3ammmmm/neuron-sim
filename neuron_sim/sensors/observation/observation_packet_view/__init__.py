"""Latest complete grouped observations delivered from a packet table."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_packet_view",
    summary="Deliver the newest complete packet per observation group with age, timeout and drop counts.",
    reference=("PacketView", "observation_packet_view"),
    kernel=("build", "PacketView", "BINDING", "Layout", "bind", "result", "emit", "observation_packet_view"),
    static=(),
    host=(),
    device_entry="observation_packet_view",
    status="simulator",
    internal=False,
)
