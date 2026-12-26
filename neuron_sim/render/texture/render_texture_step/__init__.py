"""Stream raster tiles through a shared per-geom descriptor and RGB atlas."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_texture_step",
    summary="Modulate the current raster frame by the RGB textures of its winning geoms.",
    reference=("run",),
    kernel=("build", "BLOCK", "emit", "build_resident"),
    static=("STAGES", "BINDING", "FIELDS", "MODEL_FIELDS", "RGB_ROLE", "TEXTURE_2D", "Resources", "texture_resources"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
