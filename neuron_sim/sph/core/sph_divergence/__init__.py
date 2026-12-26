"""Velocity-level SPH divergence projection on a supplied, frozen neighbor graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_divergence",
    summary="Half-relaxed Jacobi pressure impulses that remove compressive SPH velocity divergence.",
    reference=("sph_divergence",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
