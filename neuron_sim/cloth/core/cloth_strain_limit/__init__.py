"""Jacobi projection of cloth stretch along the two material axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_strain_limit",
    summary="Jacobi projection of cloth stretch along the two material axes.",
    reference=("ClothStrainLimit", "cloth_strain_limit"),
    kernel=("build", "BINDING", "ClothStrainLimit", "emit", "cloth_strain_limit"),
    static=(),
    host=(),
    device_entry="cloth_strain_limit",
    status="simulator",
    internal=False,
)
