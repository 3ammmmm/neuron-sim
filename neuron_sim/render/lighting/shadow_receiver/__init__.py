"""Receiver-plane depth bias and bilinear four-tap percentage-closer shadow comparison."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shadow_receiver",
    summary="Receiver-plane depth bias and bilinear four-tap percentage-closer shadow comparison.",
    reference=("ReceiverProjection", "ShadowReceiver", "build_shadow_receiver", "shadow_receiver"),
    kernel=("build", "BINDING", "ReceiverSpec", "ShadowReceiver", "bind", "emit", "shadow_receiver"),
    static=(),
    host=(),
    device_entry="shadow_receiver",
    status="simulator",
    internal=False,
)
