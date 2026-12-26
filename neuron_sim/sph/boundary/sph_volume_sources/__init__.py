"""Distributed SPH volume sources and sinks that exchange mass, momentum and heat with particles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_volume_sources",
    summary="Distributed SPH mass exchange between volume sources or sinks and fixed particle slots.",
    reference=("sph_volume_sources",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
