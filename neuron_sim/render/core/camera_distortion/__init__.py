"""Brown-Conrady lens warp of batched pinhole raster frames, with nearest IDs and bilinear colour."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="camera_distortion",
    summary="Brown-Conrady lens warp of batched pinhole raster frames.",
    reference=("DistortedFrame", "camera_distortion"),
    kernel=("build", "BINDING", "CameraSpec", "DistortedFrame", "bind", "emit", "camera_distortion"),
    static=(),
    host=(),
    device_entry="camera_distortion",
    status="simulator",
    internal=False,
)
