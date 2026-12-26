"""Continuum surface force on a supplied directed SPH neighborhood."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_surface_tension",
    summary="Apply a continuum surface-tension force on directed SPH neighborhoods and advance the particles.",
    reference=("sph_surface_tension",),
    kernel=("build", "BINDING", "emit", "prepare", "run", "sph_surface_tension"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
