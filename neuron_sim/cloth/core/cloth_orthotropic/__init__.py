"""Orthotropic membrane energy and internal forces in material coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_orthotropic",
    summary="Warp, weft and shear membrane energies and forces on static material triangles.",
    reference=("ClothOrthotropic", "cloth_orthotropic"),
    kernel=("build", "ClothOrthotropic", "BINDING", "emit", "cloth_orthotropic"),
    static=(),
    host=(),
    device_entry="cloth_orthotropic",
    status="simulator",
    internal=False,
)
