"""Step-integrated plastic heating for linear hardening J2 tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_plastic_heat",
    summary="Plastic work, heat and lumped nodal temperature rise of linear tetrahedra over one step.",
    reference=("FemPlasticHeat", "fem_plastic_heat"),
    kernel=("build", "FemPlasticHeat", "BINDING", "emit", "HeatKernel", "fem_plastic_heat"),
    static=(),
    host=(),
    device_entry="fem_plastic_heat",
    status="simulator",
    internal=False,
)
