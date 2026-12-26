"""Simultaneous water exchange across breakable cloth stitches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam_water",
    summary="Water transport across breakable cloth stitches with the resulting wet membrane swelling and loads.",
    reference=("ClothSeamWater", "cloth_seam_water"),
    kernel=("build", "ClothSeamWater", "emit", "cloth_seam_water"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="cloth_seam_water",
    status="simulator",
    internal=False,
)
