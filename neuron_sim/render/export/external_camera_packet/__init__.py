"""Batched, column-vector camera transforms for external renderers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="external_camera_packet",
    summary="Batched, column-vector camera transforms for external renderers.",
    reference=("CameraPacket", "external_camera_packet"),
    kernel=("build", "CameraPacket", "BINDING", "CameraSpec", "bind", "emit", "external_camera_packet"),
    static=(),
    host=(),
    device_entry="external_camera_packet",
    status="simulator",
    internal=False,
)
