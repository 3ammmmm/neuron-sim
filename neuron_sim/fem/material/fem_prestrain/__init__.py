"""Multiplicative stress-free deformation of St. Venant-Kirchhoff tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_prestrain",
    summary="Multiplicative stress-free deformation of St. Venant-Kirchhoff tetrahedra.",
    reference=("FemPrestrain", "directional_prestrain", "fem_prestrain"),
    kernel=("build", "FemPrestrain", "BINDING", "emit", "PrestrainKernel", "fem_prestrain"),
    static=(),
    host=(),
    device_entry="fem_prestrain",
    status="simulator",
    internal=False,
)
