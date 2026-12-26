"""Gravitational potential energy of body groups and its changes between frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="gravity_energy_view",
    summary="Compute body and group gravitational potential energy and its position, origin, gravity and mass changes.",
    reference=("GravityFrame", "GravityEnergyView", "gravity_energy_view"),
    kernel=("build", "GravityFrame", "GravityEnergyView", "BINDING", "emit", "prepare", "gravity_energy_view"),
    static=(),
    host=(),
    device_entry="gravity_energy_view",
    status="simulator",
    internal=False,
)
