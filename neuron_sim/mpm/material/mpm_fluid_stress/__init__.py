"""Spatial MPM fluid update with runtime stencils and node-owned forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fluid_stress",
    summary="Spatial MPM fluid update with runtime stencils and node-owned forces.",
    reference=("mpm_fluid_stress",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
