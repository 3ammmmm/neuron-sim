"""Reference masses and consistent body loads for linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_mass_load",
    summary="Element and nodal masses, inverse masses and consistent body loads of a tetrahedral reference mesh.",
    reference=("FemMassLoad", "fem_mass_load"),
    kernel=("build", "BINDING", "emit", "MassLoadKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
