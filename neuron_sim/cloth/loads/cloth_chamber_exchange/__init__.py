"""Isothermal cloth chambers with simultaneous, inventory-limited exchange."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_chamber_exchange",
    summary="Isothermal gas exchange between closed cloth chambers and the pressure loads it leaves on the mesh.",
    reference=("ClothChamberExchange", "cloth_chamber_exchange"),
    kernel=("build", "BINDING", "ClothChamberExchange", "emit", "cloth_chamber_exchange"),
    static=(),
    host=(),
    device_entry="cloth_chamber_exchange",
    status="simulator",
    internal=False,
)
