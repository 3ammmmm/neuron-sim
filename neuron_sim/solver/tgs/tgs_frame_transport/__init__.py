"""Moving-frame TGS friction for independent pairs of rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_frame_transport",
    summary="One moving-frame TGS friction substep that transports the contact history.",
    reference=("FrameHistory", "FrameStep", "tgs_frame_transport"),
    kernel=("build", "FrameHistory", "FrameStep", "BINDING", "emit", "tgs_frame_transport"),
    static=(),
    host=(),
    device_entry="tgs_frame_transport",
    status="simulator",
    internal=False,
)
