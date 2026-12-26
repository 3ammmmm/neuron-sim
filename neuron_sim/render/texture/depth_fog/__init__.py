"""Linear-light fog along perspective raster rays."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="depth_fog",
    summary="Perspective depth fog on resident pixel tiles, with runtime camera ports.",
    reference=("DepthFog", "depth_fog"),
    kernel=("build", "BINDING", "DepthFog", "emit", "FogKernel", "prepare", "depth_fog", "run"),
    static=(),
    host=(),
    device_entry="depth_fog",
    status="simulator",
    internal=False,
)
