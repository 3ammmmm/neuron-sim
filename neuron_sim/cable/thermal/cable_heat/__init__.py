"""Resident explicit thermal diffusion on a static cable graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_heat",
    summary="Resident explicit thermal diffusion on a static cable graph.",
    reference=("CableHeat", "run"),
    kernel=("build", "CableHeat", "BINDING", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
