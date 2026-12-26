"""Material-frame anisotropic conduction on linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_aniso_conduction",
    summary="Material-frame anisotropic conduction on linear tetrahedra.",
    reference=("FemAnisoConduction", "fem_aniso_conduction"),
    kernel=("build", "FemAnisoConduction", "BINDING", "emit", "ConductionKernel", "fem_aniso_conduction"),
    static=(),
    host=(),
    device_entry="fem_aniso_conduction",
    status="simulator",
    internal=False,
)
