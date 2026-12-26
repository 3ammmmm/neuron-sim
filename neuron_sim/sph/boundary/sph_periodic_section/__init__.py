"""Signed SPH mass and momentum transfers through translating planes on a periodic box."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_periodic_section",
    summary="Count signed SPH particle crossings of periodic planes and integrate mass and momentum flux.",
    reference=("sph_periodic_section",),
    kernel=("build", "emit", "pack", "run", "sph_periodic_section"),
    static=("STAGES", "FRAME", "HISTORY", "BINDING", "FIELDS"),
    host=(),
    device_entry="sph_periodic_section",
    status="simulator",
    internal=False,
)
