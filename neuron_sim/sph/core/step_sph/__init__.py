"""Opt-in Cartesian SPH advance for Sim, with its reference step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="step_sph",
    summary="Enable the Cartesian SPH advance on a simulation and read or write its state.",
    reference=("BINDING", "run"),
    kernel=(),
    static=(),
    host=("BINDING", "Config", "enable", "read_state", "write", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)
