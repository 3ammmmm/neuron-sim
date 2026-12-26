"""Current-frame camera and light poses, raster surfaces and world-space hard shadows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_shadow_step",
    summary="Current-frame camera and light poses, raster surfaces and world-space hard shadows.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes", "run"),
    static=("BINDING", "SPOT", "DIRECTIONAL", "POINT", "ShadowFrame", "light_ids"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
