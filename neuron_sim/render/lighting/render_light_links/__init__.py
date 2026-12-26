"""Camera and light layer selection in original instance order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_light_links",
    summary="Camera and light layer selection in original instance order.",
    reference=("InstanceSet", "RenderLightLinks", "render_light_links"),
    kernel=("build", "BINDING", "LinkSpec", "InstanceSet", "RenderLightLinks", "bind", "unpack", "emit",
            "render_light_links"),
    static=(),
    host=(),
    device_entry="render_light_links",
    status="simulator",
    internal=False,
)
