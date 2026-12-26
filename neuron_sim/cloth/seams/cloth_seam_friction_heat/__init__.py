"""Dissipation and heat deposition from applied cloth stitch friction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam_friction_heat",
    summary="Frictional work of sliding cloth stitches deposited as heat on the seam nodes of both sides.",
    reference=("ClothSeamFrictionHeat", "cloth_seam_friction_heat"),
    kernel=("build", "ClothSeamFrictionHeat", "BINDING", "emit", "cloth_seam_friction_heat"),
    static=(),
    host=(),
    device_entry="cloth_seam_friction_heat",
    status="simulator",
    internal=False,
)
