"""Divergence and density pressure projections on one frozen SPH frame, then one position drift."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_dual_pressure",
    summary="Velocity divergence projection, then density projection, then one position drift on a frozen frame.",
    reference=("sph_dual_pressure",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
