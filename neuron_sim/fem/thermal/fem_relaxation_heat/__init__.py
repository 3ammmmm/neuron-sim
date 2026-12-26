"""Step-and-hold Maxwell relaxation and its lumped thermal source."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_relaxation_heat",
    summary="Maxwell branch relaxation of linear tetrahedra over one hold and the heat it releases to the nodes.",
    reference=("FemRelaxationHeat", "fem_relaxation_heat"),
    kernel=("build", "FemRelaxationHeat", "BINDING", "emit", "RelaxationKernel", "fem_relaxation_heat"),
    static=(),
    host=(),
    device_entry="fem_relaxation_heat",
    status="simulator",
    internal=False,
)
