"""Explicit cable heating with static connectivity and dynamic float32 state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_dissipation_heat",
    summary="Explicit cable heating with static connectivity and dynamic float32 state.",
    reference=("CableDissipationHeat", "run"),
    kernel=("build", "CableDissipationHeat", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
