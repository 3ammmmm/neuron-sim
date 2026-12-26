"""Small-strain J2 plasticity with linear isotropic hardening on tetrahedra, with force assembly."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_plasticity",
    summary="Small-strain J2 plasticity with linear isotropic hardening on tetrahedra, with force assembly.",
    reference=("FemPlasticity", "fem_plasticity"),
    kernel=("build", "FemPlasticity", "BINDING", "emit", "PlasticityKernel", "fem_plasticity"),
    static=(),
    host=(),
    device_entry="fem_plasticity",
    status="simulator",
    internal=False,
)
