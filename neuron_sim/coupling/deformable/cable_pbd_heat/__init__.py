"""Finite thermal resistance between cable arcs and PBD material points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_pbd_heat",
    summary="Finite thermal resistance between cable arcs and PBD material points.",
    reference=("Nodes", "Side", "CablePbdHeat", "run"),
    kernel=("build", "Nodes", "Side", "CablePbdHeat", "BINDING", "emit", "prepare", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
