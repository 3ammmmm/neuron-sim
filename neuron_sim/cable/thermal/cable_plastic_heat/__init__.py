"""Irreversible cable work and explicit thermal feedback on static edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_plastic_heat",
    summary="Irreversible cable work and explicit thermal feedback on static edges.",
    reference=("CablePlasticHeat", "run"),
    kernel=("build", "CablePlasticHeat", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
