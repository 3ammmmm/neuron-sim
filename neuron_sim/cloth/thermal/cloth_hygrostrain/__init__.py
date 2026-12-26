"""Reversible orthotropic swelling of a dry cloth mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_hygrostrain",
    summary="Reversible orthotropic moisture swelling of cloth triangles relative to dry UV coordinates.",
    reference=("ClothHygrostrain", "cloth_hygrostrain"),
    kernel=("build", "ClothHygrostrain", "BINDING", "emit", "cloth_hygrostrain"),
    static=(),
    host=(),
    device_entry="cloth_hygrostrain",
    status="simulator",
    internal=False,
)
