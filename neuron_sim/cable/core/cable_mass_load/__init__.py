"""Lumped cable mass and consistent distributed forces on directed edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_mass_load",
    summary="Lumped cable node mass and consistent distributed loads on directed edges.",
    reference=("CableMassLoad", "run"),
    kernel=("build", "CableMassLoad", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
