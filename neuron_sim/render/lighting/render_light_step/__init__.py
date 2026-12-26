"""Direct lighting of current-frame raster hits with current camera and light poses."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_light_step",
    summary="Direct lighting of current-frame raster hits with current camera and light poses.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("BINDING", "LIGHT_FIELDS", "MODEL_FIELDS", "materials"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
