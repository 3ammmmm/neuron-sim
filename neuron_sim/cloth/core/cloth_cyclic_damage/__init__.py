"""Reversal-driven fatigue of orthotropic membrane triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_cyclic_damage",
    summary="Reversal-driven fatigue damage and membrane forces on orthotropic cloth triangles.",
    reference=("CyclicHistory", "ClothCyclicDamage", "cloth_cyclic_damage"),
    kernel=("build", "CyclicHistory", "ClothCyclicDamage", "BINDING", "emit", "cloth_cyclic_damage"),
    static=(),
    host=(),
    device_entry="cloth_cyclic_damage",
    status="simulator",
    internal=False,
)
