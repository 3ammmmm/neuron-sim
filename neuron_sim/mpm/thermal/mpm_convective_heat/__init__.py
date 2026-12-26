"""Particle surface convection against a prescribed nodal flow field."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_convective_heat",
    summary="Particle surface convection against a prescribed nodal flow field.",
    reference=("ConvectiveHeat", "run"),
    kernel=("build", "BINDING", "ConvectiveHeat", "HeatData", "emit", "frame", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
