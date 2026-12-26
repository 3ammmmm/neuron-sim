"""Denoising of path-traced images: an edge-avoiding à-trous filter and temporal accumulation across frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pathtrace_denoise",
    summary="Edge-avoiding à-trous filter of path-traced images guided by albedo, normal and depth; temporal blend.",
    reference=("atrous_step", "atrous", "temporal", "reproject"),
    kernel=("build", "atrous_step", "atrous", "temporal"),
    static=("ATROUS", "TEMPORAL", "WEIGHTS", "EPSILON"),
    host=(),
    device_entry="atrous",
    status="reference",
    internal=True,
    reference_entry="atrous",
    entries=(("atrous_step", "atrous_step", "One pass of the edge-avoiding filter with taps 'step' pixels apart."),
             ("temporal", "temporal", "Blend a new frame into the running mean of earlier accepted frames."),
             ("reproject", None, "Find each pixel's place in the previous frame of the same camera (host).")),
)
