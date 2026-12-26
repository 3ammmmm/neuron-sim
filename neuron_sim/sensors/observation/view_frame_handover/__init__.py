"""Continuous target coordinates across batched reference-frame handovers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_frame_handover",
    summary="Keep target poses continuous while the observed reference frame switches by priority.",
    reference=("HandoverState", "HandoverResult", "view_frame_handover"),
    kernel=("build", "HandoverState", "HandoverResult", "BINDING", "bind", "unpack", "emit", "view_frame_handover"),
    static=(),
    host=(),
    device_entry="view_frame_handover",
    status="simulator",
    internal=False,
)
