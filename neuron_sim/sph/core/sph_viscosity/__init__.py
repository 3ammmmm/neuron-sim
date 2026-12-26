"""Symmetric three-dimensional SPH viscosity on supplied undirected pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_viscosity",
    summary="Symmetric SPH viscosity forces on supplied undirected particle pairs.",
    reference=("sph_viscosity",),
    kernel=("build", "BINDING", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
