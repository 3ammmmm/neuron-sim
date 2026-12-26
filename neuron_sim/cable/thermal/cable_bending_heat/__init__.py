"""Viscous cable hinges and thermal accounting on resident NKI tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_bending_heat",
    summary="Viscous cable hinges and thermal accounting on resident NKI tiles.",
    reference=("CableBendingHeat", "run"),
    kernel=("build", "CableBendingHeat", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
