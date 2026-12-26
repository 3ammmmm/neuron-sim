"""Cloth stitches sliding along a piecewise linear material rail."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_sliding_seam",
    summary="Stitches that stick or slide with friction along a polyline rail between limits, with loads on both sides.",
    reference=("ClothSlidingSeam", "cloth_sliding_seam"),
    kernel=("build", "BINDING", "ClothSlidingSeam", "emit", "cloth_sliding_seam"),
    static=(),
    host=(),
    device_entry="cloth_sliding_seam",
    status="simulator",
    internal=False,
)
