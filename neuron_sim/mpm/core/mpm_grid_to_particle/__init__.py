"""Explicit-weight MPM grid-to-particle velocity interpolation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_grid_to_particle",
    summary="Runtime, environment-local MPM grid-to-particle velocity interpolation.",
    reference=("mpm_grid_to_particle",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
