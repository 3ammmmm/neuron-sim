"""Local triangle walks and compliant point-to-surface projections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_surface_slider",
    summary="Compliant point-to-surface XPBD where each slider walks across adjacent triangles of a mesh.",
    reference=("SurfaceSlider", "pbd_surface_slider"),
    kernel=("build", "Model", "SurfaceSlider", "BINDING", "prepare", "emit", "pbd_surface_slider"),
    static=(),
    host=(),
    device_entry="pbd_surface_slider",
    status="simulator",
    internal=False,
)
