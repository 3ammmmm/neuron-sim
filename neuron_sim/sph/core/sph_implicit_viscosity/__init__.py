"""Fixed-round implicit viscosity on a frozen, undirected SPH graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_implicit_viscosity",
    summary="Backward-Euler SPH viscosity by fixed Richardson rounds with conservative edge impulses.",
    reference=("sph_implicit_viscosity",),
    kernel=("build", "BINDING", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
