"""Rotational springs between independently sampled cloth edge frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam_rotation",
    summary="Rotational spring and damper that resists twist between two cloth panel frames sampled along a seam.",
    reference=("ClothSeamRotation", "cloth_seam_rotation"),
    kernel=("build", "ClothSeamRotation", "BINDING", "emit", "cloth_seam_rotation"),
    static=(),
    host=(),
    device_entry="cloth_seam_rotation",
    status="simulator",
    internal=False,
)
