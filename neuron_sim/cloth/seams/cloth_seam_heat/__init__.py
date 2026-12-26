"""Conservative heat exchange between material points on cloth edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam_heat",
    summary="Conductive heat exchange across cloth seams between material points on the two stitched edges.",
    reference=("ClothSeamHeat", "cloth_seam_heat"),
    kernel=("build", "ClothSeamHeat", "BINDING", "emit", "cloth_seam_heat"),
    static=(),
    host=(),
    device_entry="cloth_seam_heat",
    status="simulator",
    internal=False,
)
