"""Consistent tetrahedral mass actions on a static reference mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_consistent_mass",
    summary="Apply the consistent tetrahedral mass matrix to nodal velocity and acceleration.",
    reference=("FemConsistentMass", "run"),
    kernel=("build", "FemConsistentMass", "BINDING", "emit", "MassKernel", "fem_consistent_mass"),
    static=(),
    host=(),
    device_entry="fem_consistent_mass",
    status="simulator",
    internal=False,
)
