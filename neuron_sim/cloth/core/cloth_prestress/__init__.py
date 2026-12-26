"""Orthotropic membrane loads from a prescribed stress-free cut pattern."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_prestress",
    summary="Orthotropic membrane strains, energy and loads relative to a prescribed stress-free cut pattern.",
    reference=("ClothPrestress", "cloth_prestress"),
    kernel=("build", "ClothPrestress", "BINDING", "emit", "cloth_prestress"),
    static=(),
    host=(),
    device_entry="cloth_prestress",
    status="simulator",
    internal=False,
)
