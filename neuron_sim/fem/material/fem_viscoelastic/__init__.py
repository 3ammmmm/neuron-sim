"""Single Maxwell branch in parallel with an equilibrium StVK solid on tetrahedra, with nodal assembly."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_viscoelastic",
    summary="Single Maxwell branch in parallel with an equilibrium StVK solid on tetrahedra, with nodal assembly.",
    reference=("FemViscoelastic", "fem_viscoelastic"),
    kernel=("build", "FemViscoelastic", "BINDING", "emit", "ViscoelasticKernel", "fem_viscoelastic"),
    static=(),
    host=(),
    device_entry="fem_viscoelastic",
    status="simulator",
    internal=False,
)
