"""Matrix-free backward Euler heat balance on linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_implicit_heat",
    summary="Matrix-free backward Euler heat balance on linear tetrahedra.",
    reference=("FemImplicitHeat", "fem_implicit_heat"),
    kernel=("build", "FemImplicitHeat", "BINDING", "emit", "HeatKernel", "fem_implicit_heat"),
    static=(),
    host=(),
    device_entry="fem_implicit_heat",
    status="simulator",
    internal=False,
)
