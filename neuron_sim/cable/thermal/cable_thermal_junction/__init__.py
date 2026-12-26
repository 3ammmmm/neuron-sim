"""Implicit heat exchange on a batched, dynamically wired cable network."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_thermal_junction",
    summary="Implicit heat exchange on a batched, dynamically wired cable network.",
    reference=("CableThermalJunction", "run"),
    kernel=("build", "CableThermalJunction", "BINDING", "emit", "pack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
