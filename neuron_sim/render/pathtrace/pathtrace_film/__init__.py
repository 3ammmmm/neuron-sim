"""Film of the path tracer: sample and AOV accumulation, resolve to linear radiance, tone mapping and sRGB encoding."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pathtrace_film",
    summary="Accumulate path-traced samples and AOVs per pixel, resolve them, tone map and encode sRGB bytes.",
    reference=("accumulate", "resolve", "encode_srgb", "accumulate_aov", "resolve_aov", "tonemap"),
    kernel=("build", "emit", "accumulate", "resolve", "accumulate_aov", "tonemap"),
    static=("ACCUMULATE", "RESOLVE", "AOV", "TONEMAP", "AOV_WIDTH"),
    host=(),
    device_entry="accumulate",
    reference_entry="accumulate",
    entries=(("resolve", "resolve", "Scale accumulated sample sums by exposure over the sample count."),
             ("accumulate_aov", "accumulate_aov",
              "Add the albedo, normal and depth of every camera-ray hit to the per-pixel AOV sums."),
             ("tonemap", "tonemap", "Map linear radiance to display radiance with a filmic curve or the identity.")),
    status="reference",
    internal=True,
)
