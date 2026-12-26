"""Tiled pinhole rasterisation of depth, geom id, colour and normal images with bounded overflow replay."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="raster",
    summary="Tiled pinhole rasterisation of depth, geom id, colour and normal images with bounded overflow replay.",
    reference=("run",),
    kernel=("build", "emit", "build_resident", "sbuf_bytes"),
    static=("BINDING", "candidates", "pixels", "check_supported"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
