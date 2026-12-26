"""Tension-only membrane stresses and internal forces on material triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_tension_field",
    summary="Tension-only membrane stresses and internal forces on material triangles.",
    reference=("ClothTensionField", "cloth_tension_field"),
    kernel=("build", "ClothTensionField", "BINDING", "emit", "cloth_tension_field"),
    static=(),
    host=(),
    device_entry="cloth_tension_field",
    status="simulator",
    internal=False,
)
