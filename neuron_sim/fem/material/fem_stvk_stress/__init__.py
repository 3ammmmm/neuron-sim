"""Isotropic St. Venant-Kirchhoff second Piola-Kirchhoff stress for tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_stvk_stress",
    summary="Isotropic St. Venant-Kirchhoff second Piola-Kirchhoff stress for tetrahedra.",
    reference=("fem_stvk_stress",),
    kernel=("build", "BINDING", "emit", "fem_stvk_stress"),
    static=(),
    host=(),
    device_entry="fem_stvk_stress",
    status="chip",
    internal=False,
)
