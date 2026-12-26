"""Small-strain isotropic elasticity with linear deviatoric creep."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_creep",
    summary="Small-strain isotropic elasticity with linear deviatoric creep.",
    reference=("FemCreep", "fem_creep"),
    kernel=("build", "FemCreep", "BINDING", "emit", "CreepKernel", "fem_creep"),
    static=(),
    host=(),
    device_entry="fem_creep",
    status="simulator",
    internal=False,
)
