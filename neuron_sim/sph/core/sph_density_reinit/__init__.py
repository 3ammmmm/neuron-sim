"""Snapshot Shepard density correction for SPH fluid rows, with wall samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_density_reinit",
    summary="Shepard renormalization of SPH fluid density from directed kernel weights, with linear pressure.",
    reference=("sph_density_reinit",),
    kernel=("build", "BINDING", "emit", "run", "sph_density_reinit"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
