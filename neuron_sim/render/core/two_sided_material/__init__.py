"""Thin-surface shading with independent front and back materials and opposite-side transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="two_sided_material",
    summary="Thin-surface shading with independent front and back materials and opposite-side transmission.",
    reference=("MaterialSide", "TwoSidedMaterial", "two_sided_material"),
    kernel=("build", "TwoSidedMaterial", "BINDING", "emit", "MaterialKernel", "pack", "run", "two_sided_material"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
