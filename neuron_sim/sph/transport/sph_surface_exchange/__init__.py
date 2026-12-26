"""Ambient convection and radiation on a three-dimensional SPH free surface."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_surface_exchange",
    summary="Free-surface detection with ambient convection and radiation heat exchange for SPH particles.",
    reference=("sph_surface_exchange",),
    kernel=("build", "BINDING", "emit", "bind", "run", "sph_surface_exchange"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
