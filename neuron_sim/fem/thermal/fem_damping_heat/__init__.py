"""Material damping work and lumped heating of linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_damping_heat",
    summary="Material damping work and lumped heating of linear tetrahedra.",
    reference=("FemDampingHeat", "fem_damping_heat"),
    kernel=("build", "BINDING", "FemDampingHeat", "emit", "HeatKernel", "fem_damping_heat"),
    static=(),
    host=(),
    device_entry="fem_damping_heat",
    status="simulator",
    internal=False,
)
