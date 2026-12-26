"""Batched resistive distribution networks with current-limited DC drives."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_bus_network",
    summary="Resistive supply networks that feed current-limited DC drives, one circuit per environment.",
    reference=("NetworkResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
