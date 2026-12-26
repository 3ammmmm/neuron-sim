"""Shear-dependent SPH viscosity on a supplied undirected neighbor list."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_variable_viscosity",
    summary="Shear-dependent SPH viscosity forces and velocity update on supplied undirected pairs.",
    reference=("sph_variable_viscosity",),
    kernel=("build", "BINDING", "OUTPUTS", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
