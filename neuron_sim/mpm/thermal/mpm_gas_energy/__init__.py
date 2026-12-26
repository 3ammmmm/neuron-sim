"""Ideal-gas MPM pressure scatter and adiabatic energy update."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_gas_energy",
    summary="Ideal-gas MPM pressure scatter followed by an adiabatic energy update with external heat.",
    reference=("GasEnergy", "mpm_gas_energy"),
    kernel=("build", "GasEnergy", "BINDING", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
