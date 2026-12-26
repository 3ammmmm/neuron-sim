"""Explicit anisotropic MPM conduction with particle-local polar transport of the material axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_directional_heat",
    summary="Explicit anisotropic MPM conduction with conservative grid and particle heat exchange.",
    reference=("DirectionalHeat", "run"),
    kernel=("build", "BINDING", "DirectionalHeat", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
