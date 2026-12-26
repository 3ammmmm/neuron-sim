"""Pinhole camera observations of body-local markers with optional depth-buffer occlusion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="marker_camera_view",
    summary="Project body-local markers through selected pinhole cameras and flag occlusion by a depth buffer.",
    reference=("MarkerCameraView", "run"),
    kernel=("build", "BINDING", "MarkerCameraView", "Scene", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
