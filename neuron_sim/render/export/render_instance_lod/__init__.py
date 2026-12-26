"""External renderer LOD. Each launch processes one camera channel across environments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_instance_lod",
    summary="Screen-space level-of-detail selection with hysteresis for visible renderer instances.",
    reference=("LodHistory", "RenderInstanceLod", "render_instance_lod"),
    kernel=("build", "BINDING", "LodHistory", "RenderInstanceLod", "Frame", "emit", "run", "render_instance_lod"),
    static=(),
    host=(),
    device_entry="render_instance_lod",
    status="simulator",
    internal=False,
)
