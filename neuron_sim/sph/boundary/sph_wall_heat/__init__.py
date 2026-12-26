"""Thermal ghosts for moving SPH samples and simultaneous fluid/wall heat exchange."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_wall_heat",
    summary="Thermal ghost temperatures and simultaneous heat exchange between SPH fluid and moving walls.",
    reference=("ADIABATIC", "FIXED", "FINITE", "sph_wall_heat"),
    kernel=("build", "BINDING", "execute_ops", "emit", "sph_wall_heat"),
    static=(),
    host=(),
    device_entry="sph_wall_heat",
    status="simulator",
    internal=False,
)
