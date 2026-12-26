"""Material viscosity and assembled damping forces for linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_viscous_force",
    summary="Material viscosity and assembled damping forces for linear tetrahedra.",
    reference=("FemViscousForce", "fem_viscous_force"),
    kernel=("build", "FemViscousForce", "BINDING", "emit", "fem_viscous_force"),
    static=(),
    host=(),
    device_entry="fem_viscous_force",
    status="chip",
    internal=False,
)
