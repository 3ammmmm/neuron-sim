"""Irreversible overload damage for cloth edge stitches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam_damage",
    summary="Breakable cloth stitches whose overload damage accumulates per environment and scales the stitch force.",
    reference=("ClothSeamDamage", "advance"),
    kernel=("build", "ClothSeamDamage", "BINDING", "emit", "advance"),
    static=(),
    host=(),
    device_entry="advance",
    status="chip",
    internal=False,
    reference_entry="advance",
)
