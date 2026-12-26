"""Lumped mass and applied loads on a static triangle mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_mass_load",
    summary="Lumped node mass, inverse mass and distributed body and traction loads on cloth triangles.",
    reference=("ClothMassLoad", "cloth_mass_load"),
    kernel=("build", "ClothMassLoad", "BINDING", "emit", "cloth_mass_load"),
    static=(),
    host=(),
    device_entry="cloth_mass_load",
    status="simulator",
    internal=False,
)
