"""Conservative transport of a mass fraction on a two-material MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_species_transport",
    summary="Explicit conservative diffusion of a species mass fraction over a two-material MPM grid.",
    reference=("SpeciesTransport", "run"),
    kernel=("build", "BINDING", "SpeciesTransport", "TransportData", "Grid", "execute_ops", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
