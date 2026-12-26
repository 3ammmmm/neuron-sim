"""Signed SPH section flux through disks and inlet mass control."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_flux_control",
    summary="Measure signed SPH mass flux through disk ports and request inlet mass with PI control.",
    reference=("sph_flux_control",),
    kernel=("build", "BINDING", "emit", "run_steps", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
