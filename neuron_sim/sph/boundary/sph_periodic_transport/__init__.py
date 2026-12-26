"""Closed-box SPH heat and mass-fraction transport on minimum images."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_periodic_transport",
    summary="Exchange heat and mass fractions between SPH particle pairs on periodic minimum images.",
    reference=("sph_periodic_transport",),
    kernel=("build", "BINDING", "emit", "pack", "sph_periodic_transport"),
    static=(),
    host=(),
    device_entry="sph_periodic_transport",
    status="simulator",
    internal=False,
)
