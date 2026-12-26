"""Per-camera instance pixel counts, boxes, centroids and depth statistics from rasters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="instance_pixel_view",
    summary="Measure pixel counts, boxes, centroids and depth statistics per queried instance and camera.",
    reference=("InstancePixelView", "run"),
    kernel=("build", "InstancePixelView", "BINDING", "Spec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
