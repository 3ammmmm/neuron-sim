"""Linearly implicit Green-strain membrane step on shared cloth nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_membrane_implicit",
    summary="Linearly implicit Green strain membrane velocity and position step on shared cloth nodes.",
    reference=("ClothMembraneImplicit", "cloth_membrane_implicit"),
    kernel=("build", "BINDING", "ClothMembraneImplicit", "emit", "cloth_membrane_implicit"),
    static=(),
    host=(),
    device_entry="cloth_membrane_implicit",
    status="simulator",
    internal=False,
)
